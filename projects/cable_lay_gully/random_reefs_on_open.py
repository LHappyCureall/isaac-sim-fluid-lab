"""New reef positions every time this stage is opened in Isaac Sim.

The mesh in a usdc does not change by itself. This script runs on open, draws
three reefs again, and retargets the robot along the trained dodge.
"""
import math
import random

from omni.behavior.scripting.core import BehaviorScript
from pxr import Gf, UsdGeom, Vt

WEIGHTS = (0.95, 0.0, 2.0, 0.0)
DT = 1.0 / 60.0
SPEED = 0.45
MAX_RATE = 0.12
START_X = -7.0
GOAL_X = 6.2
SIGMA = 0.35


def sample_reefs(rng):
    xs = []
    while len(xs) < 3:
        x = rng.uniform(-4.0, 6.0)
        if all(abs(x - other) >= 2.3 for other in xs):
            xs.append(x)
    return tuple((x, rng.uniform(-0.4, 0.4)) for x in sorted(xs))


def make_bed(reefs):
    def bed(x, y):
        z = 0.04 * math.sin(x / 5.0) * math.cos(y / 3.0)
        for cx, cy in reefs:
            z += math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * SIGMA * SIGMA))
        return z
    return bed


def features(bed, x, y, yaw):
    bins = [0.0, 0.0, 0.0]
    for dist in (0.8, 1.6, 2.4, 3.2):
        for index, lateral in enumerate((-0.8, 0.0, 0.8)):
            px = x + dist * math.cos(yaw) - lateral * math.sin(yaw)
            py = y + dist * math.sin(yaw) + lateral * math.cos(yaw)
            bins[index] = max(bins[index], bed(px, py))
    return bins[2] - bins[0], bins[1]


def yaw_rate(bed, x, y, yaw):
    side, center = features(bed, x, y, yaw)
    if center > 0.12:
        desired_y = y - (WEIGHTS[0] if side >= 0.0 else -WEIGHTS[0])
    else:
        desired_y = 0.0
    desired_yaw = max(-0.45, min(0.45, 0.5 * (desired_y - y)))
    return max(-MAX_RATE, min(MAX_RATE, WEIGHTS[2] * (desired_yaw - yaw)))


def rollout(reefs):
    bed = make_bed(reefs)
    x, y, yaw = START_X, 0.0, 0.0
    path = [(x, y)]
    escape = 0.0
    for _ in range(int(80.0 / DT)):
        if x >= GOAL_X:
            break
        rate = yaw_rate(bed, x, y, yaw)
        yaw += rate * DT
        nx = x + SPEED * math.cos(yaw) * DT
        ny = y + SPEED * math.sin(yaw) * DT
        if bed(nx, ny) > 0.35 and bed(nx, ny) >= bed(x, y) - 1.0e-4:
            if escape == 0.0:
                side, _center = features(bed, x, y, yaw)
                escape = -1.0 if side >= 0.0 else 1.0
            yaw += escape * MAX_RATE * DT - rate * DT
            continue
        escape = 0.0
        x, y = nx, ny
        path.append((x, y))
    return path


def y_of_path(path):
    def y_of_x(x):
        if x <= path[0][0]:
            return path[0][1]
        if x >= path[-1][0]:
            return path[-1][1]
        for index in range(1, len(path)):
            if path[index][0] >= x:
                span = path[index][0] - path[index - 1][0]
                if span < 1.0e-6:
                    return path[index][1]
                mix = (x - path[index - 1][0]) / span
                return path[index - 1][1] + mix * (path[index][1] - path[index - 1][1])
        return path[-1][1]
    return y_of_x


class RandomReefs(BehaviorScript):
    """Draw three reefs, then walk H1 around them with the trained policy."""

    def on_init(self):
        reefs = sample_reefs(random.SystemRandom())
        bed = make_bed(reefs)
        for index, (x, y) in enumerate(reefs):
            prim = self.stage.GetPrimAtPath(f"/World/Reefs/Reef{index}")
            UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Set(Gf.Vec3d(x, y, bed(x, y) + 0.28))
        path = rollout(reefs)
        y_of_x = y_of_path(path)
        sole = float(self.prim.GetCustomData().get("sole", -1.044))
        carrier = UsdGeom.Xformable(self.stage.GetPrimAtPath("/World/UnitreeH1"))
        translate, orient = carrier.GetOrderedXformOps()[:2]
        for frame in translate.GetTimeSamples():
            x = min(GOAL_X, START_X + SPEED * (float(frame) / 60.0))
            y = y_of_x(x)
            ahead_x = min(GOAL_X, x + SPEED * 0.1)
            yaw = math.atan2(y_of_x(ahead_x) - y, max(ahead_x - x, 1.0e-4))
            root_x = x - 0.40 * math.cos(yaw)
            root_y = y - 0.40 * math.sin(yaw)
            root_z = bed(root_x, root_y) + 0.02 - sole - 0.05
            translate.Set(Gf.Vec3d(root_x, root_y, root_z), frame)
            orient.Set(Gf.Quatd(math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)), frame)
        route = UsdGeom.BasisCurves.Get(self.stage, "/World/Route")
        points = []
        cursor = path[0]
        for point in path:
            if math.hypot(point[0] - cursor[0], point[1] - cursor[1]) < 0.25 and point is not path[-1]:
                continue
            cursor = point
            points.append(Gf.Vec3f(point[0], point[1], 0.08))
        route.GetPointsAttr().Set(Vt.Vec3fArray(points))
        route.GetCurveVertexCountsAttr().Set(Vt.IntArray([len(points)]))
        print("random reefs", [(round(x, 2), round(y, 2)) for x, y in reefs], flush=True)
