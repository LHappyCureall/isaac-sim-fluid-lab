"""Overhead RGB puck sensing for the local Franka air-hockey match."""
import numpy as np
from scipy import ndimage


def find_puck(rgb):
    if rgb is None or rgb.ndim != 3:
        return None
    red, green, blue = np.moveaxis(rgb[:, :, :3].astype(np.float32), -1, 0)
    mask = (red > 125) & (green > .77*red) & (green < 1.06*red) & (blue < .76*green)
    labels, count = ndimage.label(mask)
    if count == 0:
        return None
    candidates = []
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        h, w = (sl.stop-sl.start for sl in box)
        if not (10 <= h <= 34 and 10 <= w <= 34 and .60 <= h/w <= 1.6):
            continue
        ys, xs = np.where(labels[box] == i)
        if len(xs)<95 or len(xs)/(w*h)<.47:
            continue
        candidates.append((len(xs), float(box[1].start+xs.mean()),float(box[0].start+ys.mean())))
    if not candidates:
        return None
    _, u, v = max(candidates)
    return np.array([u,v])


class OverheadRGB:
    def __init__(self, game):
        import omni.usd
        from pxr import UsdGeom, Gf
        from isaacsim.sensors.experimental.rtx import CameraSensor
        stage = omni.usd.get_context().get_stage()
        cam = UsdGeom.Camera.Define(stage, "/World/HockeyTrackingCamera")
        cam.CreateHorizontalApertureAttr(20.)
        cam.CreateVerticalApertureAttr(12.)
        cam.CreateFocalLengthAttr(20.)
        cam.CreateClippingRangeAttr((.015,4.))
        cam.MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(.545,0.,1.00)))
        self.sensor = CameraSensor(str(cam.GetPath()),resolution=(288,480),annotators=["rgb"])
        self.world = game.world
        for _ in range(16):
            self.world.render()
        self.rgb = None
        self.pixel = None

    def capture(self, renders=2):
        # One render still returns the previous pose in the local RTX pipeline.
        # Rendering twice does not advance the PhysX clock.
        for _ in range(renders):
            self.world.render()
        data,_ = self.sensor.get_data("rgb")
        self.rgb = data.numpy() if data is not None else None
        self.pixel = find_puck(self.rgb)
        return self.pixel
