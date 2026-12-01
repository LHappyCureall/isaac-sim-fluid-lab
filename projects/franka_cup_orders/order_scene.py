"""Three colored mugs, their tray slots and an overhead RGB scan."""
import numpy as np
from pxr import Gf, Sdf, UsdGeom
from cup_scene import CellScene, BENCH

IDS = "ABC"
PADS = np.array([[.365, -.145], [.465, -.145], [.565, -.145]])
SLOTS = dict(zip(IDS, [[.365, .155], [.465, .155], [.565, .155]]))
COLORS = ((.95, .012, .012), (.012, .85, .025), (.012, .035, .98))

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
