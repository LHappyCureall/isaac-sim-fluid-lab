"""Colored SDK mugs in random stock locations, contact-only grasp and placement."""
import math
import numpy as np
from scipy import ndimage

from cup_scene import CellScene, BENCH, DT
from panda_ik import joint_names
from regrasp_cell import RegraspCell
from vision import Overhead, predict
from random_orders import IDS, COLORS, SLOTS


def observations(rgb):
    image = rgb[:, :, :3].astype(np.float32)
    r, g, b = image.transpose(2, 0, 1)
    channels = [r, g, b]
    masks = [(v > 65) & (v > 1.35*np.maximum(channels[(k+1)%3],channels[(k+2)%3])+8)
             for k,v in enumerate(channels)]
    for a, c, third in ((r,b,g),(r,g,b)):
        minimum, maximum = np.minimum(a,c), np.maximum(a,c)
        masks.append((minimum > 65) & (minimum > .70*maximum) & (minimum > 1.35*third+8))
    result = {}
    for n, mask in zip(IDS, masks):
        # Include the complete stock area, exclude the tray and its colored markers.
        mask[:round(mask.shape[0]*.16)] = False
        mask[round(mask.shape[0]*.82):] = False
        groups, count = ndimage.label(mask)
        if not count:
            continue
        sizes = np.bincount(groups.ravel())[1:]
        if max(sizes) < 200:
            continue
        solid = ndimage.binary_fill_holes(groups == (sizes.argmax()+1))
        distance = ndimage.distance_transform_edt(solid)
        v,u = np.nonzero(distance >= distance.max()-.45)
        result[n] = dict(inscribed_circle=[float(u.mean()),float(v.mean())])
    return result


class RandomCupCell(RegraspCell):
    def __init__(self, app, headless, jaw_mm):
        import omni.usd
        import omni.physics.tensors as tensors
        from isaacsim.core.api import World
        from isaacsim.core.utils.viewports import set_camera_view
        from pxr import Sdf, UsdGeom
        self.app, self.headless, self.grip = app, headless, jaw_mm/1000
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/30,
                           backend="numpy", device="cpu")
        context = omni.usd.get_context()
        stage = context.get_stage()
        scene = CellScene(stage)
        scene.furniture()
        stage.RemovePrim("/World/Tray")
        scene.box("/World/Storage", (1.32,.60,.075), (.60,.14,.05), (.23,.33,.36))
        layer = stage.GetEditTarget().GetLayer()
        scene.mug((.465,-.145), 0., .054)
        for i,n in enumerate(IDS):
            path = "/World/Cup"+n
            if not Sdf.CopySpec(layer,Sdf.Path("/World/Mug"),layer,Sdf.Path(path)):
                raise RuntimeError("Failed to create cup "+n)
            root = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            root.GetOrderedXformOps()[0].Set((.275 + .095*i, -.145, BENCH+.0004))
            UsdGeom.Mesh.Get(stage,path+"/Ceramic").GetDisplayColorAttr().Set([COLORS[i]])
            scene.box("/World/Slot"+n, (*SLOTS[n],BENCH+.002), (.088,.105,.004), COLORS[i])
        stage.RemovePrim("/World/Mug")
        base, fingers = scene.robot()
        if not headless:
            set_camera_view([.96,-.76,.72],[.45,0,.15])
        self.world.reset()
        sim = tensors.create_simulation_view("numpy",backend="physx",stage_id=context.get_stage_id())
        self.simulation_view = sim
        sim.set_subspace_roots("/")
        self.arm = sim.create_articulation_view(base)
        self.cups = {n:sim.create_rigid_body_view("/World/Cup"+n) for n in IDS}
        self.contact = {n:sim.create_rigid_contact_view("/World/Cup"+n, fingers) for n in IDS}
        self.idx = np.array([0],np.uint32)
        self.dofs = [list(self.arm.shared_metatype.dof_names).index(n) for n in joint_names]
        self.carrier = None
        self.high, self.low = BENCH+.126, BENCH+.031
        self.park = np.array([.35,-.01,self.high+.12])
        self.camera = Overhead(stage,self.world)

    def capture(self):
        rgb = self.camera.capture()
        found = observations(rgb)
        observed = predict(found,self.camera_model)
        if self.rescan_name is None:
            self.stock_xy = observed
        elif self.rescan_name in observed:
            self.stock_xy[self.rescan_name] = observed[self.rescan_name]
        return rgb, found

    def grasp(self, n, pick):
        local = self.model
        if local and "position_matrix" in local:
            weights = np.array(local["matrix"])
            weights[-1] += ((self.stock_xy[n] - [.46,-.15]) / .10) @ np.array(local["position_matrix"])
            local = dict(local, matrix=weights.tolist())
        self.policy = local
        prior = len(self.samples)
        result = super().grasp(n,pick)
        if len(self.samples) > prior:
            self.samples[-1]["observed_xy"] = self.stock_xy[n].tolist()
        return result

    def placed(self,n,s):
        return (math.dist(s["xyz"][:2],SLOTS[n]) <= .008 and abs(s["xyz"][2]-.104) <= .004
                and s["tilt"] <= 5 and s["speed"] <= .015 and max(s["contact"]) < .02)

    def deliver_to_slot(self,n):
        slot = SLOTS[n]
        self.move(.55,[*self.used_xy,self.high])
        carry = self.move(1.75,[*slot,self.high],watch=n)
        self.move(1.,[*slot,self.low+.004])
        self.move(.40,grip=.04)
        self.move(.8,[*slot,self.high])
        settle = self.move(.60,watch=n)
        loaded = np.mean([min(s["contact"]) > .02 for s in carry])
        height = min(s["xyz"][2]-BENCH for s in carry)
        return dict(carry_ok=bool(loaded >= .80 and height >= .05),
                    stable=all(self.placed(n,s) for s in settle))

    def order(self, case, camera, threshold, model, collect=False):
        self.camera_model, self.model, self.collect = camera, model, collect
        self.rescan_name, self.samples = None, []
        self.reset(case)
        self.capture()
        outcomes = {}
        reason = None
        for n in case["sequence"]:
            if n not in self.stock_xy:
                reason = "missing RGB target "+n
                break
            point = self.stock_xy[n] + case["offsets"][n]
            attempts = [self.grasp(n,point)]
            if attempts[0]["probe_n"] < threshold:
                fresh = self.release_and_rescan(point,camera,n)
                if fresh is None:
                    reason = "missing RGB on retry "+n
                    outcomes[n] = dict(attempts=attempts,carry_ok=False,stable=False)
                    break
                attempts.append(self.grasp(n,fresh))
            outcomes[n] = dict(attempts=attempts, **self.deliver_to_slot(n))
        for n, outcome in outcomes.items():
            outcome["final_ok"] = self.placed(n,self.sample(n))
        placed = sum(c["carry_ok"] and c["stable"] and c["final_ok"] for c in outcomes.values())
        return dict(seed=case["seed"],case=case,cups=outcomes,placed=placed,reason=reason,
                    detected_order_names=sorted(set(case["sequence"]) & set(self.stock_xy)),
                    knocked=sorted(self.knocked),passed=bool(placed==case["count"] and not self.knocked),
                    physics_s=self.frame*DT,training_samples=self.samples)
