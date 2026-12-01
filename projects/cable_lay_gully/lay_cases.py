"""Lay the cable through the cases other than the finished single gully.

Flat sand, three reefs, a 15 degree side slope, and a 0.3 m/s cross current.
Each case keeps the same ship speed. The payout ratio stays near one, the
sheave stays just above the local seabed, and the lateral path is part of the
case. H1 walks that path with the reserve in its hands. The robot poses are kinematic.
"""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from lay_gully import (  # noqa: E402
    FRAME_DT, G, RADIUS, RESERVE_LENGTH, RHO_BODY, RHO_WATER, SEGMENT, SUBSTEPS,
    TAIL_HOLD, export_scene,
)

OUT = ROOT / "droplet_out/cable_lay_gully/cases_001"
SPEED = 0.45
RATIO = 1.01
CLEARANCE = 0.85
REEFS = ((-2.5, 0.0), (2.5, 0.0), (6.5, 0.0))


def flat_bed(x, y):
    return 0.04 * math.sin(x / 5.0) * math.cos(y / 3.0)


def reef_bed(x, y):
    z = flat_bed(x, y)
    for cx, cy in REEFS:
        z += math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * 0.35 ** 2))
    return z


def slope_bed(x, y):
    return y * math.tan(math.radians(15.0)) + 0.02 * math.sin(x / 6.0)


def reef_y(x):
    return 0.75 * math.sin(2.0 * math.pi * x / 10.0)


def zero_y(x):
    return 0.0


def current_y(x):
    return -0.20


def make_course(seconds, y_of_x, bed):
    import numpy as np
    x = -7.0
    y = y_of_x(x)
    z = bed(x, y) + CLEARANCE
    rows = [(x, y, z)]
    while x < 6.2 and len(rows) < int(seconds / FRAME_DT):
        x += SPEED * FRAME_DT
        y = y_of_x(x)
        target = bed(x, y) + CLEARANCE
        z += float(max(-0.6 * FRAME_DT, min(0.6 * FRAME_DT, target - z)))
        rows.append((x, y, z))
    return np.array(rows, dtype=np.float64)


def route_point(arc, y_of_x, bed):
    """Point an arc length ahead of the start, on the planned line."""
    x = -7.0
    y = y_of_x(x)
    left = arc
    while left > 1.0e-4:
        dx = 0.02
        ds = math.hypot(dx, y_of_x(x + dx) - y)
        take = min(left, ds)
        x += dx * take / ds
        y = y_of_x(x)
        left -= take
    return (x, y, bed(x, y) + CLEARANCE)


def centerline(y_of_x, bed):
    """Reserve lies on the route ahead of the ship. The last reserve point is the sheave."""
    import numpy as np
    reserve = int(round(RESERVE_LENGTH / SEGMENT))
    points = [np.array(route_point((reserve - 1 - i) * SEGMENT, y_of_x, bed)) for i in range(reserve)]
    sheave = points[-1]
    arc_radius = CLEARANCE
    arc_steps = max(2, int(round(0.5 * math.pi * arc_radius / SEGMENT)))
    for step in range(1, arc_steps + 1):
        angle = 0.5 * math.pi * step / arc_steps
        points.append(sheave + np.array([
            -arc_radius * math.sin(angle), 0.0, -arc_radius * (1.0 - math.cos(angle))]))
    tail = np.array([-12.0, sheave[1], bed(-12.0, sheave[1]) + RADIUS + 0.02])
    start = points[-1]
    steps = max(1, int(round(np.linalg.norm(tail - start) / SEGMENT)))
    for step in range(1, steps + 1):
        points.append(start + (tail - start) * (step / steps))
    return np.stack(points), reserve


def seabed(bed):
    import numpy as np
    import newton
    xs = np.linspace(-20.0, 20.0, 161)
    ys = np.linspace(-6.0, 6.0, 49)
    vertices = np.array([[x, y, bed(float(x), float(y))] for y in ys for x in xs], dtype=np.float32)
    nx, ny = len(xs), len(ys)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.extend((a, a + 1, a + nx, a, a + nx, a + nx + 1))
    triangles = np.array(faces, dtype=np.int32).reshape(-1, 3)
    mesh = newton.Mesh(vertices, triangles, compute_inertia=False, is_solid=True)
    return vertices, triangles, mesh


def bend_radius(points):
    import numpy as np
    if len(points) < 3:
        return 1.0e6
    radius = 1.0e6
    for index in range(1, len(points) - 1):
        a = points[index] - points[index - 1]
        b = points[index + 1] - points[index]
        cross = np.linalg.norm(np.cross(a, b))
        if cross < 1.0e-8:
            continue
        radius = min(radius, float(np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(a + b) / (2.0 * cross)))
    return radius


def seated(center, held, bed):
    import numpy as np
    free = center[held:]
    keep = [point for point in free if point[2] - bed(float(point[0]), float(point[1])) < 0.25
            and -6.0 <= point[0] <= 6.0]
    return np.array(keep) if keep else np.zeros((0, 3))


def simulate(name, bed, y_of_x, current, seconds):
    import numpy as np
    import warp as wp
    import newton

    @wp.kernel
    def apply_hydro(
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_f: wp.array[wp.spatial_vector],
        mass: wp.array[float],
        rho_body: float,
        rho_water: float,
        drag: float,
        current_y: float,
    ):
        i = wp.tid()
        if mass[i] <= 0.0:
            return
        velocity = wp.spatial_top(body_qd[i]) - wp.vec3(0.0, current_y, 0.0)
        volume = mass[i] / rho_body
        force = wp.vec3(0.0, 0.0, rho_water * volume * 9.81)
        force -= velocity * (drag * wp.length(velocity) + 12.0)
        wp.atomic_add(body_f, i, wp.spatial_vector(force, wp.vec3(0.0, 0.0, 0.0)))

    @wp.kernel
    def drive_held(
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        indices: wp.array[int],
        offsets: wp.array[wp.vec3],
        rotations: wp.array[wp.quat],
        held: int,
    ):
        i = wp.tid()
        if i >= held:
            return
        index = indices[i]
        body_q[index] = wp.transform(offsets[i], rotations[i])
        body_qd[index] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))

    course = make_course(seconds, y_of_x, bed)
    points, reserve = centerline(y_of_x, bed)
    vertices, faces, mesh = seabed(bed)
    builder = newton.ModelBuilder()
    builder.gravity = (0.0, 0.0, -G)
    builder.rigid_gap = 0.0
    ground_cfg = newton.ModelBuilder.ShapeConfig(mu=1.4, ke=2.0e5, kd=2.0e2, restitution=0.0)
    builder.add_shape_mesh(body=-1, mesh=mesh, cfg=ground_cfg, label="seabed")
    cable_cfg = newton.ModelBuilder.ShapeConfig(
        density=RHO_BODY, mu=1.1, ke=4.0e4, kd=40.0, restitution=0.0)
    rod = newton.Rod([wp.vec3(*point) for point in points], radius=RADIUS)
    rod.compute_frames()
    bodies, _joints = builder.add_rod(
        rod=rod, cfg=cable_cfg, stretch_stiffness=8.0e5, stretch_damping=40.0,
        bend_stiffness=220.0, bend_damping=8.0, twist_stiffness=80.0, twist_damping=3.0,
        label="cable", body_frame_origin="com")
    for index in bodies[-TAIL_HOLD:]:
        builder.body_mass[index] = 0.0
        builder.body_inv_mass[index] = 0.0
        builder.body_inertia[index] = wp.mat33(0.0)
        builder.body_inv_inertia[index] = wp.mat33(0.0)
    builder.color()
    model = builder.finalize()
    solver = newton.solvers.SolverVBD(
        model, iterations=8, rigid_compliant_alm=True, rigid_body_contact_buffer_size=64)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pose = state_0.body_q.numpy()
    coms = np.array([[float(pose[index][0]), float(pose[index][1]), float(pose[index][2])] for index in bodies])
    quats = np.array([[float(pose[index][3]), float(pose[index][4]), float(pose[index][5]), float(pose[index][6])]
                      for index in bodies])
    # Park the unpaid cable on the route. Releasing the high index drops it at the ship.
    offsets = wp.array([wp.vec3(*coms[i]) for i in range(reserve)], dtype=wp.vec3, device=model.device)
    rotations = wp.array([wp.quat(*quats[i]) for i in range(reserve)], dtype=wp.quat, device=model.device)
    indices = wp.array(bodies[:reserve], dtype=int, device=model.device)
    held = reserve
    started = time.perf_counter()
    samples = []
    touch = None
    print(name, "segments", len(bodies), "frames", len(course) - 1, flush=True)

    def grab(frame, position):
        pose_now = state_0.body_q.numpy()
        center = np.array([[float(pose_now[index][0]), float(pose_now[index][1]), float(pose_now[index][2])]
                           for index in bodies])
        if not np.isfinite(center).all():
            raise RuntimeError(f"{name} produced nonfinite cable positions")
        samples.append((frame, center.copy(), position.copy()))
        return center

    traveled = 0.0
    for frame in range(1, len(course)):
        step = course[frame, :2] - course[frame - 1, :2]
        traveled += float(np.hypot(step[0], step[1]))
        while (reserve - held) * SEGMENT < traveled * RATIO and held > 2:
            held -= 1
        for _sub in range(SUBSTEPS):
            state_0.clear_forces()
            wp.launch(apply_hydro, dim=model.body_count, inputs=[
                state_0.body_q, state_0.body_qd, state_0.body_f, model.body_mass,
                RHO_BODY, RHO_WATER, 35.0, current], device=model.device)
            wp.launch(drive_held, dim=reserve, inputs=[
                state_0.body_q, state_0.body_qd, indices, offsets, rotations, held],
                device=model.device)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, FRAME_DT / SUBSTEPS)
            state_0, state_1 = state_1, state_0
        if frame % 6 == 0 or frame == len(course) - 1:
            center = grab(frame, course[frame])
            if frame == len(course) - 1:
                touch = seated(center, held, bed)
            if frame % 180 == 0:
                print(name, f"t={frame / 60:.1f}", "held", held, flush=True)
    rest = course[-1]
    for extra in range(1, int(6.0 / FRAME_DT) + 1):
        frame = len(course) - 1 + extra
        for _sub in range(SUBSTEPS):
            state_0.clear_forces()
            wp.launch(apply_hydro, dim=model.body_count, inputs=[
                state_0.body_q, state_0.body_qd, state_0.body_f, model.body_mass,
                RHO_BODY, RHO_WATER, 35.0, current], device=model.device)
            wp.launch(drive_held, dim=reserve, inputs=[
                state_0.body_q, state_0.body_qd, indices, offsets, rotations, held],
                device=model.device)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, FRAME_DT / SUBSTEPS)
            state_0, state_1 = state_1, state_0
        if extra % 6 == 0 or extra == int(6.0 / FRAME_DT):
            grab(frame, rest)
    final = seated(samples[-1][1], held, bed)
    stats = dict(name=name, wall_s=time.perf_counter() - started, samples=len(samples),
                 seated=int(len(final)), radius_m=bend_radius(final))
    return stats, samples, vertices, faces, touch if touch is not None else final, final, bed


def plan_offset(points, y_of_x):
    if len(points) < 1:
        return 99.0
    return max(abs(float(point[1]) - y_of_x(float(point[0]))) for point in points)


def score_flat(final, y_of_x):
    if len(final) < 5:
        return dict(passed=False, max_offset_m=99.0, reason="cable did not seat")
    offset = plan_offset(final, y_of_x)
    return dict(passed=bool(offset <= 0.30 and bend_radius(final) >= 0.50),
                max_offset_m=offset, min_radius_m=bend_radius(final))


def score_reefs(final):
    import numpy as np
    if len(final) < 5:
        return dict(passed=False, reason="cable did not seat")
    closest = 99.0
    for point in final:
        for cx, cy in REEFS:
            closest = min(closest, float(math.hypot(point[0] - cx, point[1] - cy)))
    radius = bend_radius(final)
    return dict(passed=bool(closest >= 0.45 and radius >= 1.5),
                clearance_m=closest, min_radius_m=radius)


def score_corridor(touch, final, limit, y_of_x):
    import numpy as np
    if len(final) < 5 or len(touch) < 5:
        return dict(passed=False, reason="cable did not seat")
    drift = float(np.mean(final[:, 1]) - np.mean(touch[:, 1]))
    offset = plan_offset(final, y_of_x)
    return dict(passed=bool(offset <= limit and drift >= -0.05),
                max_offset_m=offset, settle_drift_m=drift)


def main():
    from train_target_volume_policy import configure_sdk
    configure_sdk()
    OUT.mkdir(parents=True, exist_ok=True)
    specs = (
        ("flat", flat_bed, zero_y, 0.0, "平沙：起伏 4 cm。沿 y=0 放下。合格：贴底，横向偏离不超过 0.3 m，不打圈。"),
        ("reefs", reef_bed, reef_y, 0.0, "三块礁：平沙上三座约 1 m 的礁，直线会压到礁心。路径是振幅 0.75 m 的缓弯，从礁侧绕过。合格：离开礁心至少 0.45 m，弯曲半径不小于 1.5 m。"),
        ("slope", slope_bed, zero_y, 0.0, "横坡：沿路线 15° 侧坡，往负 Y 降低。路径保持 y=0。合格：落点在 |y|≤0.5 m，停船 6 s 后不再往坡下滑动。"),
        ("current", flat_bed, current_y, 0.3, "横流：平沙，水流 +Y 方向 0.3 m/s。导缆口偏到 y=-0.20 m，迎着流放。合格：落点在 |y|≤0.5 m。"),
    )
    from add_g1 import (
        CROUCH, h1_usd, ROBOT, bootstrap, foot_drop, hold_cable, silence_physics, walk, _in_hand,
    )
    import os
    handles = bootstrap()
    from pxr import Gf, Usd, UsdGeom, Vt
    sole, height = foot_drop()
    print(f"H1 height {height:.2f} sole {sole:.3f}", flush=True)
    lines = ["# 四种工况", "",
             "船速 0.45 m/s，放缆比 1.01。未放出的缆停在规划路线上方，船走到哪里就放下一节。单沟的结果没有重跑。", ""]
    summary = []
    for name, bed, y_of_x, current, blurb in specs:
        stats, samples, vertices, faces, touch, final, _bed = simulate(name, bed, y_of_x, current, 40.0)
        if name == "flat":
            grade = score_flat(final, y_of_x)
        elif name == "reefs":
            grade = score_reefs(final)
        else:
            grade = score_corridor(touch, final, 0.5, y_of_x)
        stats.update(grade)
        physics = OUT / f"{name}.usdc"
        if physics.exists():
            physics.unlink()
        export_scene(physics, vertices, faces, samples, name)
        dest = OUT / f"h1_{name}.usdc"
        if dest.exists():
            dest.unlink()
        cable = Usd.Stage.Open(str(physics))
        frames = [int(frame) for frame in UsdGeom.PointInstancer.Get(cable, "/World/Cable").GetPositionsAttr().GetTimeSamples()]
        stage = Usd.Stage.CreateNew(str(dest))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        stage.SetTimeCodesPerSecond(60)
        stage.SetFramesPerSecond(60)
        stage.SetStartTimeCode(frames[0])
        stage.SetEndTimeCode(frames[-1])
        layer = stage.GetRootLayer()
        layer.subLayerPaths.append("./" + physics.name)
        UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        carrier = UsdGeom.Xform.Define(stage, "/World/UnitreeH1")
        translate = carrier.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        carrier.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
        robot = stage.DefinePrim(ROBOT)
        robot.GetReferences().AddReference(Path(os.path.relpath(h1_usd(), dest.parent)).as_posix())
        robot.GetVariantSet("Physics").SetVariantSelection("None")
        robot.GetVariantSet("Hands").SetVariantSelection("H1_Hands")
        stage.Load()
        silence_physics(stage)
        walk(stage, frames)
        hold_cable(stage, frames)
        course = {int(frame): row for frame, _center, row in samples}
        original = UsdGeom.PointInstancer.Get(cable, "/World/Cable").GetPositionsAttr()
        written = UsdGeom.PointInstancer.Get(stage, "/World/Cable").GetPositionsAttr()
        for frame in frames:
            row = course[frame]
            root_z = bed(float(row[0]) - 0.40, float(row[1])) + 0.02 - sole - CROUCH
            translate.Set(Gf.Vec3d(float(row[0]) - 0.40, float(row[1]), root_z), frame)
            phase = (frame / 60.0) % 1.0
            bob = 0.02 * math.sin(2.0 * math.pi * phase)
            hand = (float(row[0]), float(row[1]), root_z + 0.32 + bob)
            points = [(float(p[0]), float(p[1]), float(p[2])) for p in original.Get(frame)]
            moved = _in_hand(points, hand, bed)
            written.Set(Vt.Vec3fArray([Gf.Vec3f(*point) for point in moved]), frame)
        camera = UsdGeom.Camera.Define(stage, "/World/H1Camera")
        camera.CreateFocalLengthAttr(28.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
        view = camera.AddTransformOp()
        for frame in frames:
            row = course[frame]
            ground = bed(float(row[0]), float(row[1]))
            eye = Gf.Vec3d(float(row[0]) - 2.8, float(row[1]) - 8.0, ground + 1.8)
            target = Gf.Vec3d(float(row[0]), float(row[1]), ground + 0.8)
            view.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse(), frame)
        layer.customLayerData = {"cameraSettings": {"boundCamera": "/OmniverseKit_Persp"}, "case": name}
        layer.Save()
        print(name, "FINAL", {key: stats[key] for key in stats if key != "wall_s"}, flush=True)
        summary.append({key: (float(value) if isinstance(value, (float,)) else value) for key, value in stats.items()})
        lines += [f"## {name}", "", blurb, ""]
        for key, value in stats.items():
            if key in ("name", "samples"):
                continue
            text = f"{value:.3f}" if isinstance(value, float) else str(value)
            lines.append(f"- {key}: {text}")
        lines += ["", f"- 场景：`{dest.relative_to(ROOT).as_posix()}`", ""]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    del handles
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
