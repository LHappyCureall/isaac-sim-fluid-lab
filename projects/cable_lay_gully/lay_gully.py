"""Lay one cable across a single seabed gully.

The reserve stays coiled on the ship and is paid out through the sheave.
Constant payout keeps the sheave high and matches distance traveled, so the
cable bridges the gully. Slack payout feeds extra length and lowers the
sheave once the trench is underneath, so the cable can sit on the floor.
A run passes when the longest unsupported run is at most 2 m, the tightest
bend is at least 1.5 m, and the cable at the gully center is within 0.25 m
of the floor.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SEGMENT = 0.25
RADIUS = 0.04
RHO_BODY = 4000.0
RHO_WATER = 1025.0
G = 9.81
WATER_Z = 6.0
FRAME_DT = 1.0 / 60.0
SUBSTEPS = 6
TAIL_HOLD = 4
RESERVE_LENGTH = 22.0
SLACK_RATIO = 1.25
DRUM_RADIUS = 1.6
DRUM_PITCH = 0.22


def bed(x):
    import math
    # Floor radius at the bottom is 2.25 m, so a seated cable can stay above 1.5 m.
    return -2.0 * math.exp(-((x / 3.0) ** 2))


def seabed_mesh():
    import numpy as np
    import newton
    xs = np.linspace(-20.0, 20.0, 161)
    ys = np.linspace(-6.0, 6.0, 49)
    vertices = np.array([[x, y, bed(float(x))] for y in ys for x in xs], dtype=np.float32)
    nx, ny = len(xs), len(ys)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.extend((a, a + 1, a + nx, a, a + nx, a + nx + 1))
    mesh = newton.Mesh(vertices, np.array(faces, dtype=np.int32), compute_inertia=False, is_solid=True)
    return vertices, np.array(faces, dtype=np.int32).reshape(-1, 3), mesh


def drum_offsets(n_segments):
    """Coil ``n_segments`` of reserve beside the sheave. The last point is the sheave."""
    import numpy as np
    radius = DRUM_RADIUS
    theta = 0.0
    points = [np.zeros(3)]
    for _ in range(n_segments):
        theta += SEGMENT / radius
        radius = DRUM_RADIUS + DRUM_PITCH * theta / (2.0 * np.pi)
        points.append(np.array([radius * np.sin(theta), radius * (1.0 - np.cos(theta)), 0.0]))
    points.reverse()
    return np.stack(points)


def initial_centerline():
    """Coil the reserve on the ship, then a short length already on the approach."""
    import numpy as np
    sheave = np.array([-7.0, 0.0, 3.2])
    reserve = int(round(RESERVE_LENGTH / SEGMENT))
    points = [sheave + offset for offset in drum_offsets(reserve)]
    arc_radius = 2.5
    arc_steps = int(round(0.5 * np.pi * arc_radius / SEGMENT))
    for step in range(1, arc_steps + 1):
        angle = 0.5 * np.pi * step / arc_steps
        points.append(sheave + np.array([-arc_radius * np.sin(angle), 0.0,
                                          -arc_radius * (1.0 - np.cos(angle))]))
    tail = np.array([-12.0, 0.0, bed(-12.0) + RADIUS + 0.02])
    start = points[-1]
    steps = max(1, int(round(np.linalg.norm(tail - start) / SEGMENT)))
    for step in range(1, steps + 1):
        points.append(start + (tail - start) * (step / steps))
    return np.stack(points), int(reserve)


def head_course(max_seconds, policy):
    """Same forward speed. Slack lowers the sheave over the trench and leaves it low."""
    import numpy as np
    x, z = -7.0, 3.2
    rows = [(x, 0.0, z)]
    while x < 6.2 and len(rows) < int(max_seconds / FRAME_DT):
        x += 0.45 * FRAME_DT
        target_z = 1.15 if policy == "slack" and x > -5.5 else 3.2
        z += float(np.clip(target_z - z, -0.6 * FRAME_DT, 0.6 * FRAME_DT))
        rows.append((x, 0.0, z))
    return np.array(rows, dtype=np.float64)


def measure(points):
    import numpy as np
    zone = np.where((np.abs(points[:, 0]) < 5.5) & (points[:, 2] < 2.8))[0]
    if len(zone) < 3:
        return dict(free_span_m=99.0, min_bend_radius_m=1.0e6, floor_gap_m=99.0, passed=False)
    runs = np.split(zone, np.where(np.diff(zone) > 1)[0] + 1)
    laid = points[max(runs, key=len)]
    clearance = laid[:, 2] - np.array([bed(float(x)) for x in laid[:, 0]]) - RADIUS
    unsupported = (clearance > 0.18) & (np.abs(laid[:, 0]) < 5.5)
    longest = run = 0.0
    for index, flag in enumerate(unsupported):
        if not flag:
            longest = max(longest, run)
            run = 0.0
            continue
        if index:
            run += abs(float(laid[index, 0] - laid[index - 1, 0]))
    longest = max(longest, run)
    radius = 1.0e6
    for index in range(1, len(laid) - 1):
        a = laid[index] - laid[index - 1]
        b = laid[index + 1] - laid[index]
        cross = np.linalg.norm(np.cross(a, b))
        if cross < 1.0e-8:
            continue
        radius = min(radius, float(np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(a + b) / (2.0 * cross)))
    floor = bed(0.0)
    near = laid[np.abs(laid[:, 0]) < 1.0]
    gap = float(np.min(near[:, 2] - floor)) if len(near) else 99.0
    return dict(free_span_m=longest, min_bend_radius_m=radius, floor_gap_m=gap,
                passed=bool(longest <= 2.0 and radius >= 1.5 and gap <= 0.25))


def simulate(policy, seconds):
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
    ):
        i = wp.tid()
        if mass[i] <= 0.0:
            return
        velocity = wp.spatial_top(body_qd[i])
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
        origin: wp.vec3,
    ):
        i = wp.tid()
        if i >= held:
            return
        index = indices[i]
        body_q[index] = wp.transform(origin + offsets[i], rotations[i])
        body_qd[index] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))

    points, reserve = initial_centerline()
    course = head_course(seconds, policy)
    builder = newton.ModelBuilder()
    builder.gravity = (0.0, 0.0, -G)
    builder.rigid_gap = 0.0
    ground_cfg = newton.ModelBuilder.ShapeConfig(mu=1.4, ke=2.0e5, kd=2.0e2, restitution=0.0)
    _, _, mesh = seabed_mesh()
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
    sheave0 = np.array([-7.0, 0.0, 3.2])
    # Fixed coil on the ship. Releasing the high index peels the rim; the rest rides with the sheave.
    offsets = wp.array([wp.vec3(*(coms[i] - sheave0)) for i in range(reserve)], dtype=wp.vec3, device=model.device)
    rotations = wp.array([wp.quat(*quats[i]) for i in range(reserve)], dtype=wp.quat, device=model.device)
    indices = wp.array(bodies[:reserve], dtype=int, device=model.device)
    held = reserve
    paid = 0.0
    samples = []
    started = time.perf_counter()
    print(policy, "segments", len(bodies), "reserve", reserve, "frames", len(course) - 1, flush=True)
    for frame in range(1, len(course)):
        traveled = float(course[frame, 0] - course[0, 0])
        over = course[frame, 0] > -5.5
        ratio = SLACK_RATIO if policy == "slack" and over else 1.0
        while (reserve - held) * SEGMENT < traveled * ratio and held > 2:
            held -= 1
            paid += SEGMENT
        for sub in range(SUBSTEPS):
            alpha = sub / SUBSTEPS
            position = (1.0 - alpha) * course[frame - 1] + alpha * course[frame]
            state_0.clear_forces()
            wp.launch(apply_hydro, dim=model.body_count, inputs=[
                state_0.body_q, state_0.body_qd, state_0.body_f, model.body_mass,
                RHO_BODY, RHO_WATER, 35.0], device=model.device)
            wp.launch(drive_held, dim=reserve, inputs=[
                state_0.body_q, state_0.body_qd, indices, offsets, rotations, held,
                wp.vec3(float(position[0]), float(position[1]), float(position[2]))], device=model.device)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, FRAME_DT / SUBSTEPS)
            state_0, state_1 = state_1, state_0
        if frame % 6 == 0 or frame == len(course) - 1:
            pose = state_0.body_q.numpy()
            center = np.array([[float(pose[index][0]), float(pose[index][1]), float(pose[index][2])]
                               for index in bodies])
            if not np.isfinite(center).all():
                raise RuntimeError(f"{policy} produced nonfinite cable positions")
            samples.append((frame, center.copy(), course[frame].copy()))
            if frame % 120 == 0:
                free = center[held:]
                stats = measure(free)
                print(policy, f"t={frame / 60:.1f}", "paid", round(paid, 2),
                      "sheave", (round(float(course[frame, 0]), 2), round(float(course[frame, 2]), 2)),
                      "free_x", (round(float(free[:, 0].min()), 2), round(float(free[:, 0].max()), 2)),
                      "free_z", (round(float(free[:, 2].min()), 2), round(float(free[:, 2].max()), 2)),
                      {key: round(stats[key], 3) if isinstance(stats[key], float) else stats[key]
                       for key in stats}, flush=True)
    rest = course[-1]
    settle = int(6.0 / FRAME_DT)
    for extra in range(1, settle + 1):
        frame = len(course) - 1 + extra
        for _sub in range(SUBSTEPS):
            state_0.clear_forces()
            wp.launch(apply_hydro, dim=model.body_count, inputs=[
                state_0.body_q, state_0.body_qd, state_0.body_f, model.body_mass,
                RHO_BODY, RHO_WATER, 35.0], device=model.device)
            wp.launch(drive_held, dim=reserve, inputs=[
                state_0.body_q, state_0.body_qd, indices, offsets, rotations, held,
                wp.vec3(float(rest[0]), float(rest[1]), float(rest[2]))], device=model.device)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, FRAME_DT / SUBSTEPS)
            state_0, state_1 = state_1, state_0
        if extra % 6 == 0 or extra == settle:
            pose = state_0.body_q.numpy()
            center = np.array([[float(pose[index][0]), float(pose[index][1]), float(pose[index][2])]
                               for index in bodies])
            if not np.isfinite(center).all():
                raise RuntimeError(f"{policy} produced nonfinite cable positions")
            samples.append((frame, center.copy(), rest.copy()))
    center = samples[-1][1]
    stats = measure(center[held:])
    stats.update(policy=policy, seconds=seconds, samples=len(samples),
                 wall_s=time.perf_counter() - started, final_sheave=course[-1].tolist())
    print(policy, "FINAL", {key: stats[key] for key in ("free_span_m", "min_bend_radius_m", "floor_gap_m", "passed")}, flush=True)
    return stats, samples, points


def export_scene(dest, vertices, faces, samples, course_name):
    import os
    from lab_paths import require_isaac_sim_root
    sdk = require_isaac_sim_root()
    usd_ext, = (sdk / "extscache").glob("omni.usd.libs-*")
    bin_dir = usd_ext / "bin"
    handles = [os.add_dll_directory(str(path)) for path in (bin_dir, sdk / "kit", sdk / "kit" / "python")]
    os.environ["PXR_PLUGINPATH_NAME"] = str(bin_dir / "usd")
    sys.path.insert(0, str(usd_ext))
    from pxr import Gf, Sdf, Usd, UsdGeom as U, UsdLux, UsdShade, Vt
    del handles
    import numpy as np
    if dest.exists():
        raise FileExistsError(dest)
    stage = Usd.Stage.CreateNew(str(dest))
    U.SetStageMetersPerUnit(stage, 1.0)
    U.SetStageUpAxis(stage, U.Tokens.z)
    world = U.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.SetTimeCodesPerSecond(60)
    stage.SetFramesPerSecond(60)
    stage.SetStartTimeCode(int(samples[0][0]))
    stage.SetEndTimeCode(int(samples[-1][0]))

    def material(name, color, opacity=1.0, roughness=0.55):
        mat = UsdShade.Material.Define(stage, "/World/Materials/" + name)
        surf = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Shader")
        surf.CreateIdAttr("UsdPreviewSurface")
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
        return mat

    sand = material("Sand", (0.45, 0.40, 0.30))
    cable = material("Cable", (0.05, 0.18, 0.16), roughness=0.35)
    water = material("Water", (0.05, 0.28, 0.42), opacity=0.18, roughness=0.05)
    ground = U.Mesh.Define(stage, "/World/Seabed")
    ground.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    ground.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    ground.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    ground.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(sand)
    sheet = U.Mesh.Define(stage, "/World/WaterSurface")
    sheet.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in
                                          ((-20, -6, WATER_Z), (20, -6, WATER_Z), (20, 6, WATER_Z), (-20, 6, WATER_Z))]))
    sheet.CreateFaceVertexCountsAttr([4])
    sheet.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    sheet.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(sheet.GetPrim()).Bind(water)
    inst = U.PointInstancer.Define(stage, "/World/Cable")
    bead = U.Sphere.Define(stage, "/World/Cable/Bead")
    bead.CreateRadiusAttr(RADIUS)
    UsdShade.MaterialBindingAPI.Apply(bead.GetPrim()).Bind(cable)
    inst.CreatePrototypesRel().SetTargets([bead.GetPath()])
    count = len(samples[0][1])
    inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(count, np.int32)))
    positions = inst.CreatePositionsAttr()
    for frame, center, _sheave in samples:
        positions.Set(Vt.Vec3fArray.FromNumpy(center.astype(np.float32)), int(frame))
    dome = UsdLux.DomeLight.Define(stage, "/World/Studio")
    dome.CreateIntensityAttr(500.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.CreateIntensityAttr(1800.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 20.0, 0.0))
    camera = U.Camera.Define(stage, "/World/GullyCamera")
    camera.CreateFocalLengthAttr(28.0)
    eye, target = Gf.Vec3d(0.0, -14.0, 2.2), Gf.Vec3d(0.0, 0.0, -0.6)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"boundCamera": str(camera.GetPath())},
        "measurement": course_name}
    stage.GetRootLayer().Save()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--policy", choices=("constant", "slack", "both"), default="both")
    parser.add_argument("--output", type=Path, default=ROOT / "droplet_out/cable_lay_gully/gully_001")
    args = parser.parse_args()
    from train_target_volume_policy import configure_sdk
    configure_sdk()
    policies = ("constant", "slack") if args.policy == "both" else (args.policy,)
    args.output.mkdir(parents=True, exist_ok=True)
    vertices, faces, _mesh = seabed_mesh()
    report = ["# 单沟铺缆", "",
              "沟在路线中点，宽约 8 m，最深 2 m，沟底弯曲半径约 2.3 m。缆半径 4 cm。备缆卷在船上，只从导缆口放出。合格：悬空不超过 2 m，弯曲半径不小于 1.5 m，沟心缆离底不超过 0.25 m。",
              ""]
    results = []
    for policy in policies:
        stats, samples, _initial = simulate(policy, args.seconds)
        results.append(stats)
        dest = args.output / f"{policy}.usdc"
        if not dest.exists():
            export_scene(dest, vertices, faces, samples, policy)
        report.append(f"## {policy}")
        report.append("")
        report.append(f"- 悬空 {stats['free_span_m']:.2f} m")
        report.append(f"- 最小弯曲半径 {stats['min_bend_radius_m']:.2f} m")
        report.append(f"- 沟心离底 {stats['floor_gap_m']:.2f} m")
        report.append(f"- 合格 {stats['passed']}")
        report.append("")
    (args.output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    (args.output / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
