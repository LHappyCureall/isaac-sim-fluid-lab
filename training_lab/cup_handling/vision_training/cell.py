"""PhysX execution and measured RGB observation for randomized cup pickup."""
import math
import numpy as np

from cup_scene import BENCH, DT
from order_scene import OrderScene
from panda_ik import ik, qhome, joint_names, vel
from vision import IDS, PADS, SLOTS, Overhead, detect, predict, baseline


def conditions(seed, jitter, belt=False):
    rng = np.random.default_rng(seed)
    names = list(str(n) for n in rng.permutation(list(IDS)))
    sequence = "".join(rng.permutation(list(IDS)))
    while True:
        pads = PADS + rng.uniform(-jitter, jitter, (3,2)) / 1000
        if belt:
            pads[:,0] = [.335, .43, .535] + rng.uniform(-.004,.004,3)
        if min(np.linalg.norm(pads[a]-pads[b]) for a,b in ((0,1),(1,2),(0,2)))>=.093:
            break
    return dict(seed=seed, jitter_mm=jitter, layout="".join(names), sequence=sequence,
                xy={n:p.tolist() for n,p in zip(names,pads)},
                yaw={n:float(rng.uniform(-20,20)) for n in IDS},
                mass={n:float(rng.uniform(.049,.059)) for n in IDS})


class Cell:
    def __init__(self, app, headless, jaw_mm, belt=False):
        import omni.usd
        import omni.physics.tensors as tensors
        from isaacsim.core.api import World
        from isaacsim.core.utils.viewports import set_camera_view
        from pxr import UsdGeom, UsdPhysics, Gf
        self.app, self.headless, self.grip = app, headless, jaw_mm/1000
        self.world = World(stage_units_in_meters=1.,physics_dt=DT,rendering_dt=1/30,backend="numpy",device="cpu")
        ctx=omni.usd.get_context()
        stage=ctx.get_stage()
        scene=OrderScene(stage)
        scene.add_cups("ABC",np.random.default_rng(1))
        base,fingers=scene.robot()
        if belt:
            body=UsdGeom.Xform.Define(stage,"/World/IndexConveyor")
            body.AddTranslateOp().Set(Gf.Vec3d(0,0,0))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateKinematicEnabledAttr(True)
            scene.box("/World/IndexConveyor/Surface",(.435,-.145,BENCH+.003),(.48,.14,.006),(.16,.20,.22))
            for i in range(8):
                # Painted transverse marks make the moving carrier visible.
                marker=UsdGeom.Cube.Define(stage,f"/World/IndexConveyor/Stripe{i}")
                marker.CreateSizeAttr(1.)
                marker.AddTranslateOp().Set(Gf.Vec3d(.255+.052*i,-.145,BENCH+.0061))
                marker.AddScaleOp().Set(Gf.Vec3f(.002,.132,.0002))
                marker.CreateDisplayColorAttr([(.40,.44,.46)])
        if not headless:
            set_camera_view([.96,-.76,.72],[.45,0,.15])
        self.world.reset()
        sim=tensors.create_simulation_view("numpy",backend="physx",stage_id=ctx.get_stage_id())
        self.simulation_view = sim
        sim.set_subspace_roots("/")
        self.arm=sim.create_articulation_view(base)
        self.cups={n:sim.create_rigid_body_view("/World/Cup"+n) for n in IDS}
        self.contact={n:sim.create_rigid_contact_view("/World/Cup"+n,fingers) for n in IDS}
        self.carrier=sim.create_rigid_body_view("/World/IndexConveyor") if belt else None
        self.idx=np.array([0],np.uint32)
        self.dofs=[list(self.arm.shared_metatype.dof_names).index(n) for n in joint_names]
        self.high=BENCH+.126
        self.low=BENCH+.031
        self.park=np.array([.35,-.01,self.high+.12])
        self.camera=Overhead(stage,self.world)

    def reset(self,c):
        self.frame=0
        self.knocked=set()
        self.travel=0.
        self.belt_speed=0.
        self.jaw=.04
        self.target=self.park.copy()
        self.q=qhome.copy()
        for _ in range(12):
            self.q=ik(self.q,self.park,0.,.100)
        self.q[7:]=self.jaw
        self.last_ref=self.q.copy()
        self.cmd=self.arm.get_dof_positions().copy()
        self.cmd[0,self.dofs]=self.q
        self.arm.set_dof_positions(self.cmd,self.idx)
        self.arm.set_dof_velocities(np.zeros_like(self.cmd),self.idx)
        self.arm.set_dof_position_targets(self.cmd,self.idx)
        if self.carrier:
            origin=np.array([[0,0,0,0,0,0,1]],np.float32)
            self.carrier.set_transforms(origin,self.idx)
            self.carrier.set_kinematic_targets(origin,self.idx)
        self.surface=BENCH+(.006 if self.carrier else 0.)
        for n,body in self.cups.items():
            angle=math.radians(c["yaw"][n])/2
            pose=[*c["xy"][n],self.surface+.0004,0,0,math.sin(angle),math.cos(angle)]
            body.set_transforms(np.array([pose],np.float32),self.idx)
            body.set_velocities(np.zeros((1,6),np.float32),self.idx)
            body.set_masses(np.array([c["mass"][n]],np.float32),self.idx)
        self.move(.35)

    def sample(self,n):
        pose=self.cups[n].get_transforms()[0].astype(float)
        f=np.linalg.norm(self.contact[n].get_normal_contact_force_matrix(DT).reshape(2,3),axis=1)
        speed=float(np.linalg.norm(self.cups[n].get_velocities()[0,:3]))
        if not np.isfinite(np.r_[pose,f,speed]).all():
            raise ValueError("Invalid body/contact reading")
        tilt=math.degrees(math.acos(np.clip(1.-2*(pose[3]**2+pose[4]**2),-1.,1.)))
        return dict(xyz=pose[:3].tolist(),tilt=tilt,speed=speed,contact=f.tolist())

    def move(self,seconds,end=None,grip=None,watch=None):
        start=self.target.copy()
        end=start if end is None else np.array(end,float)
        g0=self.jaw
        grip=g0 if grip is None else grip
        count=round(seconds/DT)
        observations=[]
        for i in range(1,count+1):
            if not self.app.is_running():
                raise InterruptedError("Isaac Sim closed")
            t=i/count
            u=t*t*(3-2*t)
            if self.frame%3==0:
                if np.any(start!=end) or g0!=grip or np.max(np.abs(self.q[:7]-self.last_ref[:7]))>.001:
                    ref=ik(self.q,start+(end-start)*u,0.,.100)
                    ref[7:]=g0+(grip-g0)*u
                    self.q+=np.clip(ref-self.q,-vel*3*DT*.8,vel*3*DT*.8)
                    self.last_ref=ref
                self.cmd[0,self.dofs]=self.q
                self.arm.set_dof_position_targets(self.cmd,self.idx)
            if self.carrier:
                self.travel+=self.belt_speed*DT
                pose=np.array([[self.travel,0,0,0,0,0,1]],np.float32)
                self.carrier.set_kinematic_targets(pose,self.idx)
            self.world.step(render=False)
            self.frame+=1
            if not self.headless and self.frame%4==0:
                self.world.render()
            if self.frame%6==0 or i==count:
                for n,body in self.cups.items():
                    p=body.get_transforms()[0]
                    if not np.isfinite(p).all():
                        raise ValueError("Invalid pose")
                    if 1.-2*(p[3]**2+p[4]**2)<math.cos(math.radians(30)) or p[2]<BENCH-.01:
                        self.knocked.add(n)
                if watch:
                    observations.append(self.sample(watch))
        self.target=end
        self.jaw=grip
        return observations

    def capture(self):
        rgb=self.camera.capture()
        return rgb,detect(rgb)

    def truth(self):
        return {n:self.sample(n)["xyz"][:2] for n in IDS}

    def placed(self,n,s):
        return (math.dist(s["xyz"][:2],SLOTS[n])<=.008 and abs(s["xyz"][2]-.104)<=.004
                and s["tilt"]<=5 and s["speed"]<=.015 and max(s["contact"])<.02)

    def grasp(self,n,pick):
        z=self.surface+.031
        self.move(1.15,[*pick,self.high])
        self.move(1.,[*pick,z])
        self.move(.45,grip=self.grip)
        before=self.sample(n)
        self.move(.40,[*pick,z+.022])
        probe=self.move(.15,watch=n)
        score=min(float(np.median([s["contact"][k] for s in probe])) for k in range(2))
        return dict(probe_n=score, actual_lift_mm=(probe[-1]["xyz"][2]-self.surface)*1000,
                    at_close_xy=before["xyz"][:2],command_xy=list(pick))

    def deliver(self,n,pick):
        slot=SLOTS[n]
        self.move(.55,[*pick,self.high])
        carry=self.move(1.75,[*slot,self.high],watch=n)
        self.move(1.,[*slot,self.low+.004])
        self.move(.40,grip=.04)
        self.move(.8,[*slot,self.high])
        settle=self.move(.60,watch=n)
        bilateral=sum(min(s["contact"])>.02 for s in carry)/len(carry)
        lift=min(s["xyz"][2]-BENCH for s in carry)
        return dict(bilateral_fraction=bilateral,min_lift_mm=lift*1000,
                    carry_ok=bool(bilateral>=.8 and lift>=.05),
                    stable=all(self.placed(n,s) for s in settle))

    def release_and_rescan(self,pick,model,n):
        self.move(.40,[*pick,self.surface+.031])
        self.move(.30,grip=.04)
        self.move(.75,[*pick,self.high])
        self.move(.9,self.park)
        return predict(self.capture()[1],model).get(n)

    def evaluate(self,c,model,mode,threshold=None,bias=None,lead=1.):
        self.reset(c)
        initial=self.truth()
        stock_motion={}
        selected=c["sequence"]
        if self.carrier:
            selected=c["layout"][1]
            self.belt_speed=.006
            arrived=False
            for _ in range(48):
                self.move(.20)
                locations=predict(self.capture()[1],model)
                if selected in locations and locations[selected][0]>=.462:
                    arrived=True
                    break
            if not arrived:
                return dict(seed=c["seed"],mode=mode,passed=False,reason="arrival timeout",cups={})
            before_pos=locations[selected]
            self.move(.30)
            if mode=="indexed":
                self.belt_speed=0.
                self.move(.20)
            rgb,found=self.capture()
            now=predict(found,model).get(selected)
            if now is None:
                return dict(seed=c["seed"],mode=mode,passed=False,reason="lost target",cups={})
            estimated_v=np.clip((now-before_pos)/.30,-.012,.012)
            correction=estimated_v*2.42*lead if mode=="moving" else np.zeros(2)
            stock_motion={n:float(self.truth()[n][0]-initial[n][0]) for n in IDS}
        else:
            rgb,found=self.capture()
            correction=np.zeros(2)
        positions=baseline(rgb) if mode=="fixed" else predict(found,model)
        truth=self.truth()
        errors={n:1000*math.dist(x,truth[n]) for n,x in positions.items()}
        outcomes={}
        for n in selected:
            if n not in positions:
                break
            point=np.asarray(positions[n])+correction
            first=point if bias is None else point+np.asarray(bias)
            attempts=[self.grasp(n,first)]
            use=first
            if threshold is not None and attempts[0]["probe_n"]<threshold:
                fresh=self.release_and_rescan(first,model,n)
                if fresh is None:
                    break
                attempts.append(self.grasp(n,fresh))
                use=fresh
            outcome=self.deliver(n,use)
            outcome.update(attempts=attempts,first_probe_lift_ok=attempts[0]["actual_lift_mm"]>=12)
            outcomes[n]=outcome
        final={n:self.sample(n) for n in IDS}
        for n,m in outcomes.items():
            m["final_ok"]=self.placed(n,final[n])
            m["slot_error_mm"]=1000*math.dist(final[n]["xyz"][:2],SLOTS[n])
        others=[n for n in IDS if n not in selected]
        bypass={n:final[n]["xyz"][0]-initial[n][0] for n in others}
        passed=(len(outcomes)==len(selected) and not self.knocked
                and all(m["carry_ok"] and m["stable"] and m["final_ok"] for m in outcomes.values())
                and all(d>.015 and abs(final[n]["xyz"][1]-initial[n][1])<.02 and abs(final[n]["xyz"][2]-self.surface)<.004 for n,d in bypass.items()))
        return dict(seed=c["seed"],jitter_mm=c["jitter_mm"],mode=mode,sequence=selected,layout=c["layout"],
                    initial_xy=initial,intercept_lead_fraction=lead if self.carrier else None,errors_mm=errors,cups=outcomes,knocked=sorted(self.knocked),passed=bool(passed),
                    physics_s=self.frame*DT,belt_travel_m=self.travel,pre_pick_motion_m=stock_motion,
                    bypass_m=bypass,command_bias_m=bias)
