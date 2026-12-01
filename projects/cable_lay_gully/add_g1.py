"""Put a Unitree H1 on the finished gully lay.

The laid cable on the seabed stays as simulated. The H1 walk is authored joint poses, not a learned policy. The reserve that used to
float at the sheave is carried in the hands, and the free end runs from the
hands down to where that cable meets the ground. H1 walks on the seabed.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

def h1_usd():
    """Unitree H1 from the Isaac Sim asset pack. This repo does not vendor the model."""
    from lab_paths import require_isaac_sim_root
    return require_isaac_sim_root() / "assets/isaac_6.2/Isaac/Robots/Unitree/H1/h1.usd"


SCENE_DIR = ROOT / "droplet_out/cable_lay_gully/gully_001"
ROBOT = "/World/UnitreeH1/Robot"
SIDE_OFFSET = -0.75
CYCLE = 1.0
CROUCH = 0.05
STEP_TRAVEL = 0.45 * CYCLE * 0.5
SWING_LIFT = 0.08


def bootstrap():
    from lab_paths import require_isaac_sim_root
    sdk = require_isaac_sim_root()
    usd_ext, = (sdk / "extscache").glob("omni.usd.libs-*")
    bin_dir = usd_ext / "bin"
    handles = [os.add_dll_directory(str(path)) for path in (bin_dir, sdk / "kit", sdk / "kit" / "python")]
    os.environ["PXR_PLUGINPATH_NAME"] = str(bin_dir / "usd")
    sys.path.insert(0, str(usd_ext))
    return handles


def foot_drop():
    """Rest-pose sole height below the H1 root, in meters."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(h1_usd()))
    robot = stage.GetDefaultPrim()
    robot.GetVariantSet("Physics").SetVariantSelection("None")
    robot.GetVariantSet("Hands").SetVariantSelection("H1_Hands")
    stage.Load()
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(robot).ComputeAlignedRange()
    sole = float(box.GetMin()[2])
    height = float(box.GetMax()[2] - box.GetMin()[2])
    if height < 1.2 or height > 2.2:
        raise RuntimeError(f"H1 bbox height {height:.2f} m is not the standing robot")
    return sole, height


def sheave_pose(frame, policy):
    """Match lay_gully.head_course. Returns the payout the hands hold."""
    x, z = -7.0, 3.2
    for _ in range(int(frame)):
        if x >= 6.2:
            break
        x += 0.45 / 60.0
        target_z = 1.15 if policy == "slack" and x > -5.5 else 3.2
        z += max(-0.6 / 60.0, min(0.6 / 60.0, target_z - z))
    return x, z


def _vec3(value):
    from pxr import Gf
    return Gf.Vec3d(float(value[0]), float(value[1]), float(value[2]))


def _quat(value):
    from pxr import Gf
    return Gf.Quatd(float(value.real) if hasattr(value, "real") else float(value[0]),
                    Gf.Vec3d(*(float(v) for v in (value.imaginary if hasattr(value, "imaginary") else value[1:]))))


def _set_vec(attr, value, frame=None):
    from pxr import Gf
    typed = (Gf.Vec3d if "d" in str(attr.GetTypeName()) else Gf.Vec3f)(
        float(value[0]), float(value[1]), float(value[2]))
    if frame is None:
        attr.Set(typed)
    else:
        attr.Set(typed, frame)


def _set_quat(attr, value, frame=None):
    from pxr import Gf
    typed = value if "d" in str(attr.GetTypeName()) else Gf.Quatf(value)
    if frame is None:
        attr.Set(typed)
    else:
        attr.Set(typed, frame)


def _center(prim):
    from pxr import Usd, UsdGeom
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return (box.GetMin() + box.GetMax()) * 0.5


def bed_z(x):
    import math
    return -2.0 * math.exp(-((x / 3.0) ** 2))


def silence_physics(stage):
    """Drop joints that PhysX cannot build between static hand bodies."""
    from pxr import Usd
    count = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)):
        if "Joint" in prim.GetTypeName():
            prim.SetActive(False)
            count += 1
        if prim.HasAttribute("physics:rigidBodyEnabled"):
            prim.GetAttribute("physics:rigidBodyEnabled").Set(False)
    if count < 10:
        raise RuntimeError(f"expected the hand joints, found {count}")
    return count


def _rest_pose(prim):
    return (_vec3(prim.GetAttribute("xformOp:translate").Get()),
            _quat(prim.GetAttribute("xformOp:orient").Get()))


def _write_pose(prim, translate, orient, frame):
    _set_vec(prim.GetAttribute("xformOp:translate"), translate, frame)
    _set_quat(prim.GetAttribute("xformOp:orient"), orient, frame)


def _aim(rest_from, rest_to, new_from, new_to, rest_orient):
    from pxr import Gf
    before = Gf.Vec3d(*(rest_to[i] - rest_from[i] for i in range(3)))
    after = Gf.Vec3d(*(new_to[i] - new_from[i] for i in range(3)))
    if before.GetLength() < 1.0e-5 or after.GetLength() < 1.0e-5:
        return rest_orient
    turn = Gf.Rotation()
    turn.SetRotateInto(before, after)
    return turn.GetQuat() * rest_orient


def _knee(hip, ankle, length):
    import math
    dx = ankle[0] - hip[0]
    dz = ankle[2] - hip[2]
    dist = min(max(math.hypot(dx, dz), 1.0e-4), 2.0 * length - 1.0e-4)
    # Equal thigh and shin: the angle at the hip is acos(dist / (2 length)).
    cosine = max(-1.0, min(1.0, dist / (2.0 * length)))
    angle = math.acos(cosine)
    direction = (dx / dist, dz / dist)
    forward = (-dz / dist, dx / dist)
    return (hip[0] + length * (math.cos(angle) * direction[0] + math.sin(angle) * forward[0]),
            hip[1],
            hip[2] + length * (math.cos(angle) * direction[1] + math.sin(angle) * forward[1]))


def _stride(phase):
    """Stance on the first half of the cycle, swing on the second."""
    import math
    if phase < 0.5:
        return STEP_TRAVEL * (0.5 - phase / 0.5), 0.0
    unit = (phase - 0.5) / 0.5
    return STEP_TRAVEL * (unit - 0.5), SWING_LIFT * math.sin(math.pi * unit)


def hold_cable(stage, frames):
    """Keep both hands together in front of the waist. The cable leaves that grip."""
    import math
    from pxr import Gf
    rest = {}
    centers = {}
    for side, grip_y in (("left", 0.05), ("right", -0.05)):
        for name in (f"{side}_shoulder_pitch_link", f"{side}_shoulder_roll_link",
                     f"{side}_shoulder_yaw_link", f"{side}_elbow_link", f"{side}_hand"):
            prim = stage.GetPrimAtPath(f"{ROBOT}/{name}")
            rest[name] = _rest_pose(prim)
        centers[side] = (grip_y, _vec3(_center(stage.GetPrimAtPath(f"{ROBOT}/{side}_hand"))))
    for frame in frames:
        bob = 0.02 * math.sin(2.0 * math.pi * ((frame / 60.0) / CYCLE % 1.0))
        for side, (grip_y, hand) in centers.items():
            pivot = rest[f"{side}_shoulder_pitch_link"][0]
            grip = Gf.Vec3d(0.40, grip_y, 0.32 + bob)
            rotation = Gf.Rotation()
            rotation.SetRotateInto(hand - pivot, grip - pivot)
            turn = rotation.GetQuat()
            for name in (f"{side}_shoulder_pitch_link", f"{side}_shoulder_roll_link",
                         f"{side}_shoulder_yaw_link", f"{side}_elbow_link", f"{side}_hand"):
                origin, orient = rest[name]
                _write_pose(stage.GetPrimAtPath(f"{ROBOT}/{name}"),
                            pivot + rotation.TransformDir(origin - pivot), turn * orient, frame)


def gully_bed(x, y=0.0):
    import math
    return -2.0 * math.exp(-((float(x) / 3.0) ** 2))


def _touchdown(points, bed=gully_bed):
    """First index after which the whole rest of the chain stays on the seabed.

    The opening frames only have the tail on the floor, so a short run of low
    points is not enough. Everything before this index is still the reserve.
    """
    gaps = [point[2] - bed(point[0], point[1]) for point in points]
    for index in range(len(points)):
        if all(value <= 0.40 for value in gaps[index:]):
            return index
    return len(points) - 1


def _in_hand(points, hand, bed=gully_bed):
    """Carry the airborne reserve in the hand and drape it onto the laid cable."""
    import math
    touch = _touchdown(points, bed)
    if touch < 2:
        return points
    drape = min(14, touch - 1)
    bundle = touch - drape
    carried = []
    for index in range(max(bundle - 1, 0)):
        angle = index * 1.15
        carried.append((
            hand[0] - 0.04 - 0.015 * (index // 6),
            hand[1] + 0.06 * math.sin(angle),
            hand[2] + 0.06 * math.cos(angle),
        ))
    # The cable passes through the hand, then leaves toward the laid tail.
    carried.append((hand[0], hand[1], hand[2]))
    end = points[touch]
    start = carried[-1] if carried else (hand[0], hand[1], hand[2])
    for step in range(1, drape + 1):
        unit = step / drape
        x = start[0] + (end[0] - start[0]) * unit
        y = start[1] + (end[1] - start[1]) * unit
        z = start[2] + (end[2] - start[2]) * unit
        z -= math.sin(math.pi * unit) * 0.12
        floor = bed(x, y) + 0.06
        carried.append((x, y, max(z, floor)))
    carried.extend(points[touch + 1:])
    return carried


def carry(stage, source, frames, policy, sole):
    """Move the floating reserve from the sheave into the robot's hands."""
    from pxr import Gf, UsdGeom, Vt
    original = UsdGeom.PointInstancer.Get(source, "/World/Cable").GetPositionsAttr()
    attr = UsdGeom.PointInstancer.Get(stage, "/World/Cable").GetPositionsAttr()
    for frame in frames:
        x, _sheave_z = sheave_pose(frame, policy)
        bob = 0.02 * math_sin(frame)
        root_z = bed_z(x) + 0.02 - sole - CROUCH
        hand = (x + 0.40, SIDE_OFFSET, root_z + 0.32 + bob)
        points = [(float(p[0]), float(p[1]), float(p[2])) for p in original.Get(frame)]
        moved = _in_hand(points, hand)
        attr.Set(Vt.Vec3fArray([Gf.Vec3f(*point) for point in moved]), frame)


def math_sin(frame):
    import math
    return math.sin(2.0 * math.pi * ((frame / 60.0) / CYCLE % 1.0))


def walk(stage, frames):
    """Author a step cycle. Each link is a sibling, so every bone is posed."""
    rest = {}
    for side in ("left", "right"):
        for name in (f"{side}_hip_pitch_link", f"{side}_knee_link", f"{side}_ankle_link"):
            prim = stage.GetPrimAtPath(f"{ROBOT}/{name}")
            if not prim.IsValid():
                raise RuntimeError(f"missing {name}")
            rest[name] = _rest_pose(prim)
    for frame in frames:
        phase = (frame / 60.0) / CYCLE % 1.0
        for index, side in enumerate(("left", "right")):
            leg_phase = (phase + 0.5 * index) % 1.0
            hip_t, hip_q = rest[f"{side}_hip_pitch_link"]
            knee_t, knee_q = rest[f"{side}_knee_link"]
            ankle_t, ankle_q = rest[f"{side}_ankle_link"]
            offset, lift = _stride(leg_phase)
            hip = (hip_t[0], hip_t[1], hip_t[2])
            ankle = (hip[0] + offset, hip[1], ankle_t[2] + CROUCH + lift)
            knee = _knee(hip, ankle, hip[2] - knee_t[2])
            _write_pose(stage.GetPrimAtPath(f"{ROBOT}/{side}_hip_pitch_link"), hip,
                        _aim(hip_t, knee_t, hip, knee, hip_q), frame)
            _write_pose(stage.GetPrimAtPath(f"{ROBOT}/{side}_knee_link"), knee,
                        _aim(knee_t, ankle_t, knee, ankle, knee_q), frame)
            _write_pose(stage.GetPrimAtPath(f"{ROBOT}/{side}_ankle_link"), ankle, ankle_q, frame)


def compose(policy, sole):
    from pxr import Gf, Usd, UsdGeom

    source = SCENE_DIR / f"{policy}.usdc"
    dest = SCENE_DIR / f"h1_{policy}.usdc"
    if dest.exists():
        dest.unlink()
    cable = Usd.Stage.Open(str(source))
    times = UsdGeom.PointInstancer.Get(cable, "/World/Cable").GetPositionsAttr().GetTimeSamples()
    stage = Usd.Stage.CreateNew(str(dest))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(60)
    stage.SetFramesPerSecond(60)
    stage.SetStartTimeCode(times[0])
    stage.SetEndTimeCode(times[-1])
    layer = stage.GetRootLayer()
    layer.subLayerPaths.append("./" + source.name)

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    carrier = UsdGeom.Xform.Define(stage, "/World/UnitreeH1")
    translate = carrier.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    orient = carrier.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    # Face +X, the direction the payout travels, so the side view is a profile.
    orient.Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))

    robot = stage.DefinePrim(ROBOT)
    relative = Path(os.path.relpath(h1_usd(), dest.parent)).as_posix()
    robot.GetReferences().AddReference(relative)
    if not robot.GetVariantSet("Physics").GetVariantNames():
        raise RuntimeError("H1 reference did not compose")
    robot.GetVariantSet("Physics").SetVariantSelection("None")
    robot.GetVariantSet("Hands").SetVariantSelection("H1_Hands")
    stage.Load()
    joints = silence_physics(stage)
    print(f"disabled joints {joints}", flush=True)
    frames = [int(frame) for frame in times]
    walk(stage, frames)
    hold_cable(stage, frames)
    for frame in frames:
        x, _sheave_z = sheave_pose(frame, policy)
        ground = bed_z(x) + 0.02 - sole - CROUCH
        translate.Set(Gf.Vec3d(x, SIDE_OFFSET, ground), frame)
    carry(stage, cable, frames, policy, sole)

    camera = UsdGeom.Camera.Define(stage, "/World/H1Camera")
    camera.CreateFocalLengthAttr(28.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
    view = camera.AddTransformOp()
    for frame in frames:
        x, _sheave_z = sheave_pose(frame, policy)
        ground = bed_z(x) + 0.02
        eye = Gf.Vec3d(x - 2.8, -8.5, ground + 1.8)
        target = Gf.Vec3d(x + 0.2, SIDE_OFFSET, ground + 0.9)
        view.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse(), frame)

    layer.customLayerData = {
        "cameraSettings": {"boundCamera": "/OmniverseKit_Persp"},
        "robot": "Unitree H1",
        "cable": policy,
    }
    layer.Save()
    return dest, len(times)


def verify(dest, policy, sole):
    """Feet stay on the seabed, the legs are out of phase, and the hand joints are off."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(dest))
    robot = stage.GetPrimAtPath(ROBOT)
    stage.Load()
    active = [prim for prim in Usd.PrimRange(robot) if "Joint" in prim.GetTypeName() and prim.IsActive()]
    if active:
        raise RuntimeError(f"{dest.name} still has {len(active)} active joints")
    meshes = [prim for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()) if prim.IsA(UsdGeom.Mesh)]
    points = sum(len(UsdGeom.Mesh(prim).GetPointsAttr().Get() or []) for prim in meshes)
    if points < 100000:
        raise RuntimeError(f"{dest.name} composed {points} points")
    for frame, expect_swing in ((6, False), (36, True)):
        cache = UsdGeom.BBoxCache(Usd.TimeCode(frame), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        left = cache.ComputeWorldBound(stage.GetPrimAtPath(f"{ROBOT}/left_ankle_link")).ComputeAlignedRange()
        right = cache.ComputeWorldBound(stage.GetPrimAtPath(f"{ROBOT}/right_ankle_link")).ComputeAlignedRange()
        x, _sheave_z = sheave_pose(frame, policy)
        floor = bed_z(x) + 0.02
        left_gap = float(left.GetMin()[2]) - floor
        right_gap = float(right.GetMin()[2]) - floor
        lead = abs(float(left.GetMin()[0]) - float(right.GetMin()[0]))
        print(
            dest.name, "frame", frame, "points", points,
            "sole_gap", (round(left_gap, 3), round(right_gap, 3)),
            "step", round(lead, 3),
            flush=True,
        )
        stance = min(left_gap, right_gap)
        if abs(stance) > 0.08:
            raise RuntimeError(f"{dest.name} stance foot is {stance:.2f} m off the seabed")
        if expect_swing and lead < 0.05:
            raise RuntimeError(f"{dest.name} legs are not stepping")
    attr = UsdGeom.PointInstancer.Get(stage, "/World/Cable").GetPositionsAttr()
    for frame in (int(attr.GetTimeSamples()[0]), 936):
        x, _sheave_z = sheave_pose(frame, policy)
        bob = math_sin(frame) * 0.02
        hand_z = bed_z(x) + 0.02 - sole - CROUCH + 0.32 + bob
        hand = (x + 0.40, SIDE_OFFSET, hand_z)
        points = attr.Get(frame)
        nearest = min(((p[0] - hand[0]) ** 2 + (p[1] - hand[1]) ** 2 + (p[2] - hand[2]) ** 2) ** 0.5 for p in points)
        overhead = max(float(p[2]) for p in points)
        print(
            dest.name, "frame", frame, "cable_gap", round(nearest, 3),
            "zmax", round(overhead, 2), "hand_z", round(hand_z, 2),
            flush=True,
        )
        if nearest > 0.05:
            raise RuntimeError(f"{dest.name} frame {frame} cable is {nearest:.2f} m from the hands")
        if overhead > hand_z + 1.0:
            raise RuntimeError(f"{dest.name} frame {frame} cable still reaches z {overhead:.2f}")


def timesample(stage):
    from pxr import UsdGeom
    samples = UsdGeom.Xformable(stage.GetPrimAtPath("/World/UnitreeH1")).GetTranslateOp().GetTimeSamples()
    return int(samples[0])


def main():
    handles = bootstrap()
    sole, height = foot_drop()
    print(f"H1 height {height:.2f} m, sole {sole:.3f} m", flush=True)
    for policy in ("slack", "constant"):
        dest, keys = compose(policy, sole)
        print(policy, dest.name, "keys", keys, flush=True)
        verify(dest, policy, sole)
    del handles


if __name__ == "__main__":
    main()
