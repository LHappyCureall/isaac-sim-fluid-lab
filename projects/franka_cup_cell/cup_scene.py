"""A contact-grasped SDK mug and a finite gravity dispenser (all lengths in m)."""
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom as G, UsdLux, UsdPhysics as P, UsdShade, Vt
from omni.physx.scripts import particleUtils, physicsUtils

ROOT = Path(os.environ["ISAAC_PATH"])
MUG = ROOT / "exts/isaacsim.pip.newton/pip_prebundle/mujoco_warp/test_data/mug"
SCALE = .72
BENCH = .10
FILL = np.array([.515, 0.])
TRAY = np.array([.425, .155])
PARK = np.array([.665, 0.])
GATE_Z = .181
DT = 1/120
N = 5 * 5 * 15
DOSE_ML = 10.
ML = DOSE_ML/N


class CellScene:
    def __init__(self, stage):
        self.stage = stage
        self.mat = UsdShade.Material.Define(stage, "/World/GripMaterial")
        p = P.MaterialAPI.Apply(self.mat.GetPrim())
        p.CreateStaticFrictionAttr(.9)
        p.CreateDynamicFrictionAttr(.75)
        p.CreateRestitutionAttr(0.)

    def collide(self, prim):
        P.CollisionAPI.Apply(prim)
        cfg = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        cfg.CreateContactOffsetAttr(.0007)
        cfg.CreateRestOffsetAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.mat, materialPurpose="physics")

    def box(self, path, xyz, size, color=None, angles=None):
        b = G.Cube.Define(self.stage, path)
        b.CreateSizeAttr(1.)
        b.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        if angles is not None:
            b.AddRotateXYZOp().Set(Gf.Vec3f(*angles))
        b.AddScaleOp().Set(Gf.Vec3f(*size))
        self.collide(b.GetPrim())
        if color is None:
            b.MakeInvisible()
        else:
            b.CreateDisplayColorAttr([color])
        return b

    def robot(self):
        from panda_ik import joint_names
        asset = Path(os.environ.get("CUP_CELL_FRANKA_USD", ROOT/"assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda"))
        if not asset.is_file():
            raise FileNotFoundError(asset)
        prim = G.Xform.Define(self.stage, "/World/Franka").GetPrim()
        prim.GetReferences().AddReference(asset.as_posix())
        from pxr import Usd
        parts = {p.GetName(): p for p in Usd.PrimRange(prim) if p.GetName().startswith("panda_")}
        for p in Usd.PrimRange(prim):
            if p.HasAPI(P.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
            if p.HasAPI(P.CollisionAPI):
                self.collide(p)
        base = parts["panda_link0"]
        art = PhysxSchema.PhysxArticulationAPI.Apply(base)
        art.CreateEnabledSelfCollisionsAttr(False)
        art.CreateSolverPositionIterationCountAttr(32)
        art.CreateSolverVelocityIterationCountAttr(8)
        for i, name in enumerate(joint_names):
            angular = i < 7
            unit = 180/math.pi if angular else 1.
            drive = P.DriveAPI.Apply(parts[name], "angular" if angular else "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr((2200 if i<4 else 900)/unit if angular else 1300.)
            drive.CreateDampingAttr((100 if i<4 else 35)/unit if angular else 18.)
            drive.CreateMaxForceAttr((87,87,87,87,12,12,12,20,20)[i])
        fingers = [str(parts[n].GetPath()) for n in ("panda_leftfinger","panda_rightfinger")]
        return str(base.GetPath()), fingers

    def mug(self, xy, yaw, mass):
        root = G.Xform.Define(self.stage, "/World/Mug")
        root.AddTranslateOp().Set(Gf.Vec3d(*xy, BENCH+.0004))
        root.AddRotateZOp().Set(yaw)
        P.RigidBodyAPI.Apply(root.GetPrim())
        P.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)
        PhysxSchema.PhysxContactReportAPI.Apply(root.GetPrim()).CreateThresholdAttr(0.)
        vertices, indices, counts = [], [], []
        for line in (MUG/"mug.obj").read_text().splitlines():
            if line.startswith("v "):
                x,y,z = map(float, line.split()[1:4])
                vertices.append((x,-z,y))
            elif line.startswith("f "):
                face = [int(token.split("/")[0])-1 for token in line.split()[1:]]
                indices.extend(face)
                counts.append(len(face))
        mesh = G.Mesh.Define(self.stage, "/World/Mug/Ceramic")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices,np.float32)*(.01*SCALE)))
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([(.75,.40,.14)])
        # Use the SDK's ring of boxes and its handle assembly, preserving the hollow interior.
        xml = ET.parse(MUG/"mug.xml")
        defs = {d.get("class"): d.find("geom") for d in xml.findall(".//default[@class]")}
        body = xml.find(".//body[@name='mug']")
        handle = body.find("body")
        holder = G.Xform.Define(self.stage, "/World/Mug/HandleProxy")
        holder.AddTranslateOp().Set(Gf.Vec3d(*(np.fromstring(handle.get("pos"),sep=" ")*SCALE)))
        holder.AddRotateXOp().Set(90.)
        for parent, path in [(body,"/World/Mug"),(handle,str(holder.GetPath()))]:
            for i,g in enumerate(parent.findall("geom")):
                if g.get("type")=="mesh":
                    continue
                pos = np.fromstring(g.get("pos"),sep=" ")*SCALE
                key = g.get("class")
                size = np.fromstring(g.get("size") or defs[key].get("size"),sep=" ")*SCALE
                name = f"{path}/Collider{i}"
                if g.get("type")=="cylinder":
                    base = G.Cylinder.Define(self.stage,name)
                    base.CreateRadiusAttr(size[0])
                    base.CreateHeightAttr(size[1]*2)
                    base.AddTranslateOp().Set(Gf.Vec3d(*pos))
                    self.collide(base.GetPrim())
                    base.MakeInvisible()
                else:
                    angles = np.fromstring(g.get("euler","0 0 0"),sep=" ")
                    self.box(name, pos, size*2, angles=angles)

    def dispenser(self, scene_path):
        for name in ("Hopper","Gate"):
            root = G.Xform.Define(self.stage, "/World/"+name)
            root.AddTranslateOp().Set(Gf.Vec3d(*PARK, GATE_Z))
            body = P.RigidBodyAPI.Apply(root.GetPrim())
            body.CreateKinematicEnabledAttr(True)
        for axis in range(2):
            for i,sign in enumerate((-1,1)):
                center = [0.,0.,.043]
                center[axis] = sign*.013
                size = [.029,.029,.084]
                size[axis] = .004
                self.box(f"/World/Hopper/Wall{axis}{i}", center,size,(.13,.41,.47))
        self.box("/World/Gate/Slide",(0.,0.,0.),(.031,.031,.003),(.19,.22,.24))
        spacing = .003
        xyz = [(PARK[0]+i*spacing,PARK[1]+j*spacing,GATE_Z+.004+k*spacing)
               for k in range(15) for i in range(-2,3) for j in range(-2,3)]
        ps = "/World/ParticleSystem"
        particleUtils.add_physx_particle_system(self.stage,ps,simulation_owner=scene_path,
            particle_contact_offset=.003,fluid_rest_offset=.0015,solid_rest_offset=.0015,
            contact_offset=.0018,rest_offset=.0007,solver_position_iterations=12,
            max_velocity=3.,enable_ccd=True)
        fluid = "/World/WaterMaterial"
        particleUtils.add_pbd_particle_material(self.stage,fluid,cohesion=.01,viscosity=.002)
        physicsUtils.add_physics_material_to_prim(self.stage,self.stage.GetPrimAtPath(ps),fluid)
        water = particleUtils.add_physx_particleset_points(self.stage,"/World/Water",xyz,[(0,0,0)]*N,
            [.003]*N,ps,True,True,0,ML*.001,0.)
        water.CreateDisplayColorAttr([(.02,.47,.85)])
        return water

    def furniture(self):
        self.box("/World/Bench",(.47,0.,.075),(.60,.60,.05),(.23,.33,.36))
        self.box("/World/Tray",(*TRAY,BENCH+.002),(.115,.10,.004),(.12,.52,.44))
        sun=UsdLux.DistantLight.Define(self.stage,"/World/Key")
        sun.CreateIntensityAttr(2300.)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(-25,35,-15))
        UsdLux.DomeLight.Define(self.stage,"/World/Fill").CreateIntensityAttr(600.)
