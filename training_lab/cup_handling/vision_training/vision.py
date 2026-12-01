"""RGB-only cup detection, pixel-to-table calibration, and the fixed-pad baseline."""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

IDS = "ABC"
PADS = np.array([[.365, -.145], [.465, -.145], [.565, -.145]])
SLOTS = dict(zip(IDS, [[.365, .155], [.465, .155], [.565, .155]]))
FEATURES = ("centroid", "inscribed_circle")


def masks(rgb):
    image = rgb[:, :, :3].astype(float)
    return [(image[:, :, i] > 65) & (image[:, :, i] > 1.25 * image[:, :, (i+1)%3]+10)
            & (image[:, :, i] > 1.25 * image[:, :, (i+2)%3]+10) for i in range(3)]


def detect(rgb):
    result = {}
    for name, mask in zip(IDS, masks(rgb)):
        h = mask.shape[0]
        mask[:int(.24*h)] = False
        mask[int(.77*h):] = False
        groups, count = ndimage.label(mask)
        if not count:
            continue
        sizes = np.bincount(groups.ravel())
        component = groups == (np.argmax(sizes[1:])+1)
        if component.sum() < 200:
            continue
        solid = ndimage.binary_fill_holes(component)
        v, u = np.nonzero(solid)
        distance = ndimage.distance_transform_edt(solid)
        ys, xs = np.nonzero(distance >= distance.max()-.45)
        result[name] = {"centroid": [float(u.mean()), float(v.mean())],
                        "inscribed_circle": [float(xs.mean()), float(ys.mean())]}
    return result


def baseline(rgb):
    h, w = rgb.shape[:2]
    channels = masks(rgb)
    names = []
    for x, _ in PADS:
        u = round(w*(.5+(x-.465)/(.78-.15)))
        counts = [int(m[h//2-23:h//2+23, u-23:u+23].sum()) for m in channels]
        names.append(IDS[int(np.argmax(counts))] if max(counts)>=30 else "?")
    return {} if sorted(names)!=list(IDS) else {name:PADS[i].copy() for i,name in enumerate(names)}


def predict(detection, model):
    matrix = np.asarray(model["affine_m"])
    return {n: np.r_[row[model["feature"]], 1.] @ matrix for n, row in detection.items()}


def fit(train, validation):
    candidates = []
    for feature in FEATURES:
        pixels, labels = [], []
        for row in train:
            for n, reading in row["detect"].items():
                pixels.append([*reading[feature], 1.])
                labels.append(row["label_xy"][n])
        matrix, _, rank, _ = np.linalg.lstsq(pixels, labels, rcond=None)
        if rank != 3:
            raise ValueError("Degenerate camera calibration")
        model = {"feature":feature,"affine_m":matrix.tolist()}
        errors = [float(np.linalg.norm(x-row["label_xy"][n])*1000) for row in validation
                  for n,x in predict(row["detect"],model).items()]
        if len(errors)!=3*len(validation):
            raise ValueError("Missing validation detections")
        model["validation_mean_mm"] = float(np.mean(errors))
        model["validation_worst_mm"] = max(errors)
        candidates.append(model)
    return min(candidates,key=lambda m:m["validation_mean_mm"]), candidates


class Overhead:
    def __init__(self, stage, world):
        from isaacsim.sensors.experimental.rtx import CameraSensor
        from pxr import Gf, UsdGeom
        camera = UsdGeom.Camera.Define(stage,"/World/PickCamera")
        camera.CreateHorizontalApertureAttr(20.)
        camera.CreateVerticalApertureAttr(15.)
        camera.CreateFocalLengthAttr(20.)
        camera.CreateClippingRangeAttr((.02,4.))
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(.465,-.145,.78)))
        self.sensor = CameraSensor(str(camera.GetPath()), resolution=(360,480), annotators=["rgb"])
        self.world = world
        for _ in range(18):
            world.render()

    def capture(self):
        import omni.replicator.core as rep
        # Flush PhysX transforms to Fabric, then wait for an annotation of this pose.
        self.world.render()
        rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False, wait_for_render=True)
        data, _ = self.sensor.get_data("rgb")
        if data is None:
            raise RuntimeError("Empty RTX frame")
        return np.array(data.numpy()[...,:3], dtype=np.uint8, copy=True)
