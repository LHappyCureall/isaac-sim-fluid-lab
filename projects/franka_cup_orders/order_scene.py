"""Three colored SDK mugs, a shared finite reservoir, and one RGB order scan."""
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics
from omni.physx.scripts import particleUtils, physicsUtils
from cup_scene import CellScene, BENCH, PARK, ML

GATE_Z = .168

IDS = "ABC"
GOALS = dict(zip(IDS, (5., 10., 15.)))
PADS = np.array([[.365, -.145], [.465, -.145], [.565, -.145]])
SLOTS = dict(zip(IDS, [[.365, .155], [.465, .155], [.565, .155]]))
COLORS = ((.95,.012,.012), (.012,.85,.025), (.012,.035,.98))
N = 1350

class OrderScene(CellScene):
    def add_cups(self, layout, rng):
        self.furniture()
        self.stage.RemovePrim("/World/Tray")
        layer = self.stage.GetEditTarget().GetLayer()
        for i, name in enumerate(IDS):
            tint = COLORS[i]
            xy = PADS[layout.index(name)] + rng.uniform(-.0025,.0025,2)
            self.mug(xy, float(rng.uniform(-6,6)), float(rng.uniform(.049,.059)))
            root = "/World/Cup" + name
            if not Sdf.CopySpec(layer, Sdf.Path("/World/Mug"), layer, Sdf.Path(root)):
                raise RuntimeError("Failed to instance cup "+name)
            self.stage.RemovePrim("/World/Mug")
            UsdGeom.Mesh.Get(self.stage, root+"/Ceramic").GetDisplayColorAttr().Set([tint])
            self.box("/World/Slot"+name, (*SLOTS[name], BENCH+.002), (.095,.11,.004), tint)

    def reservoir(self, owner):
        for name in ("Hopper","Gate","LeftGate"):
            root = UsdGeom.Xform.Define(self.stage, "/World/"+name)
            root.AddTranslateOp().Set(Gf.Vec3d(*PARK,GATE_Z))
            UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
        for axis, width in enumerate((.018,.0145)):
            for j,sign in enumerate((-1,1)):
                size=[.040,.033,.11]
                center=[0.,0.,.056]
                size[axis]=.004
                center[axis]=sign*width
                self.box(f"/World/Hopper/Wall{axis}{j}",center,size,(.18,.4,.44))
        for name, sign in (("Gate",1),("LeftGate",-1)):
            self.box("/World/"+name+"/Slide",(sign*.0105,0.,0.),(.021,.034,.003),(.15,.17,.19))
        # A fixed nozzle restricts the stream across the moving shutter seam.
        for i, sign in enumerate((-1,1)):
            self.box(f"/World/Hopper/Nozzle{i}",(0.,sign*.011,.005),
                (.032,.010,.004),(.20,.45,.48))
        for axis,width in enumerate((.018,.0145)):
            for j,sign in enumerate((-1,1)):
                size=[.040,.033,.008]
                center=[0.,0.,-.007]
                size[axis]=.004
                center[axis]=width*sign
                self.box(f"/World/Hopper/Guide{axis}{j}",center,size,(.18,.4,.44))
        # Initialize above the machined inlet shelves with a full contact margin.
        self.box("/World/Hopper/Lid",(0.,0.,.113),(.040,.034,.003),(.18,.4,.44))
        xyz=[(PARK[0]+i*.003, (j-2.5)*.003, GATE_Z+.013+k*.003)
             for k in range(25) for i in range(-4,5) for j in range(6)]
        system="/World/ParticleSystem"
        particleUtils.add_physx_particle_system(self.stage,system,simulation_owner=owner,
            particle_contact_offset=.003,fluid_rest_offset=.0015,solid_rest_offset=.0015,
            contact_offset=.0018,rest_offset=.0007,solver_position_iterations=12,max_velocity=3.,enable_ccd=True)
        material="/World/WaterMaterial"
        particleUtils.add_pbd_particle_material(self.stage,material,cohesion=.01,viscosity=.002)
        physicsUtils.add_physics_material_to_prim(self.stage,self.stage.GetPrimAtPath(system),material)
        water=particleUtils.add_physx_particleset_points(self.stage,"/World/Water",xyz,[(0,0,0)]*N,
            [.003]*N,system,True,True,0,ML*.001,0.)
        water.CreateDisplayColorAttr([(.025,.48,.88)])
        return water

def scan_pads(stage, world, out):
    from isaacsim.sensors.experimental.rtx import CameraSensor
    from PIL import Image
    cam=UsdGeom.Camera.Define(stage,"/World/PickCamera")
    cam.CreateHorizontalApertureAttr(20.)
    cam.CreateVerticalApertureAttr(15.)
    cam.CreateFocalLengthAttr(20.)
    cam.CreateClippingRangeAttr((.02,4.))
    cam.MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(.465,-.145,.78)))
    sensor=CameraSensor(str(cam.GetPath()),resolution=(360,480),annotators=["rgb"])
    for _ in range(20):
        world.render()
    data,_=sensor.get_data("rgb")
    if data is None:
        raise RuntimeError("Missing pick camera frame")
    rgb=np.asarray(data.numpy())[...,:3].astype(np.uint8)
    Image.fromarray(rgb).save(out/"pick_camera.png")
    h,w=rgb.shape[:2]
    pixels=[]
    names=[]
    for x,_ in PADS:
        u=round(w*(.5+(x-.465)/(.78-.15)))
        crop=rgb[h//2-23:h//2+23,u-23:u+23].astype(float)
        counts=[int(((crop[:,:,k]>65)&(crop[:,:,k]>1.25*crop[:,:,(k+1)%3]+10)&
                     (crop[:,:,k]>1.25*crop[:,:,(k+2)%3]+10)).sum()) for k in range(3)]
        pixels.append(counts)
        names.append(IDS[int(np.argmax(counts))] if max(counts)>=30 else "?")
    return "".join(names),pixels
