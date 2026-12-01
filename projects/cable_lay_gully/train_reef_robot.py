"""Put H1 on the random-reef lays, and test a real hand joint on the cable.

The avoidance weights are the ones already scored on 30 unseen seabeds. This
run places the robot on those lays and checks the grasp separately: a fixed
joint, anchored at the cable's real center, holds one segment while the hand
moves. Opening the joint leaves that segment free, with nothing else pinning it.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

OUT = ROOT / "droplet_out/cable_lay_gully/reef_random_001"
SPEED = 0.45
CLEARANCE = 0.85
HOLD_LIMIT = 0.02
DROP_LIMIT = 0.05


def grasp_test():
    """Hold one free cable segment on the moving hand, then let it fall."""
    import numpy as np
    import warp as wp
    import newton
    from lay_gully import FRAME_DT, G, RHO_BODY, RHO_WATER

    hand0 = (0.0, 0.0, 1.15)
    nodes = [(0.0, 0.0, 1.15), (0.0, 0.0, 0.90), (0.0, 0.0, 0.65),
             (0.0, 0.0, 0.40), (0.0, 0.05, 0.22), (0.25, 0.05, 0.22)]
    builder = newton.ModelBuilder()
    builder.gravity = (0.0, 0.0, -G)
    builder.rigid_gap = 0.0
    ground = newton.ModelBuilder.ShapeConfig(mu=1.0, ke=2.0e5, kd=2.0e2, restitution=0.0)
    builder.add_shape_box(body=-1, hx=4.0, hy=4.0, hz=0.05,
                          xform=wp.transform(wp.vec3(0.0, 0.0, -0.05), wp.quat_identity()),
                          cfg=ground, label="floor")
    hand = builder.add_body(
        xform=wp.transform(wp.vec3(*hand0), wp.quat_identity()),
        mass=1.0, is_kinematic=True, lock_inertia=True, label="hand")
    cable_cfg = newton.ModelBuilder.ShapeConfig(
        density=RHO_BODY, mu=0.4, ke=4.0e4, kd=40.0, restitution=0.0)
    rod = newton.Rod([wp.vec3(*point) for point in nodes], radius=0.02)
    rod.compute_frames()
    bodies, _joints = builder.add_rod(
        rod=rod, cfg=cable_cfg, stretch_stiffness=8.0e5, stretch_damping=40.0,
        bend_stiffness=220.0, bend_damping=8.0, twist_stiffness=80.0, twist_damping=3.0,
        label="cable", body_frame_origin="com")
    mouth = bodies[0]
    grasp = builder.add_joint_fixed(
        hand, mouth, parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.125), wp.quat_identity()),
        label="grasp", enabled=False)
    builder.color()
    model = builder.finalize()
    solver = newton.solvers.SolverVBD(
        model, iterations=6, rigid_compliant_alm=True, rigid_body_contact_buffer_size=64)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = newton.CollisionPipeline(model)
    pose = state_0.body_q.numpy()
    initial_q = pose.copy()
    initial_qd = state_0.body_qd.numpy().copy()
    mouth_xyz = np.array([float(pose[mouth][0]), float(pose[mouth][1]), float(pose[mouth][2])])
    offset = mouth_xyz - np.array(hand0)
    anchor = model.joint_X_p.numpy()
    anchor[grasp] = (float(offset[0]), float(offset[1]), float(offset[2]), 0.0, 0.0, 0.0, 1.0)
    model.joint_X_p.assign(anchor)

    @wp.kernel
    def hydro(body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
              body_f: wp.array[wp.spatial_vector], mass: wp.array[float], skip: int):
        i = wp.tid()
        if i == skip or mass[i] <= 0.0:
            return
        velocity = wp.spatial_top(body_qd[i])
        volume = mass[i] / RHO_BODY
        force = wp.vec3(0.0, 0.0, RHO_WATER * volume * 9.81)
        force -= velocity * (35.0 * wp.length(velocity) + 12.0)
        wp.atomic_add(body_f, i, wp.spatial_vector(force, wp.vec3(0.0, 0.0, 0.0)))

    def reset(closed):
        state_0.body_q.assign(initial_q)
        state_0.body_qd.assign(initial_qd)
        state_1.body_q.assign(initial_q)
        state_1.body_qd.assign(initial_qd)
        enabled = model.joint_enabled.numpy()
        enabled[grasp] = closed
        model.joint_enabled.assign(enabled)
        solver.reset(state_0, flags=0)
        solver.reset(state_1, flags=0)
        return pipeline.contacts()

    def run(closed):
        nonlocal state_0, state_1
        contacts = reset(closed)
        gaps = []
        drop = 0.0
        start_z = float(offset[2] + hand0[2])
        for frame in range(1, 121):
            origin = (0.30 * frame / 120.0, 0.15 * frame / 120.0, hand0[2])
            target = tuple(origin[axis] + float(offset[axis]) for axis in range(3))
            for _sub in range(6):
                state_0.clear_forces()
                wp.launch(hydro, dim=model.body_count, inputs=[
                    state_0.body_q, state_0.body_qd, state_0.body_f, model.body_mass, hand],
                    device=model.device)
                pose_now = state_0.body_q.numpy()
                pose_now[hand] = (*origin, 0.0, 0.0, 0.0, 1.0)
                state_0.body_q.assign(pose_now)
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, FRAME_DT / 6)
                state_0, state_1 = state_1, state_0
            mouth_now = state_0.body_q.numpy()[mouth]
            if not np.isfinite(mouth_now).all():
                return dict(finite=False, gap_m=99.0, drop_m=0.0)
            gap = math.dist(target, (float(mouth_now[0]), float(mouth_now[1]), float(mouth_now[2])))
            gaps.append(gap)
            drop = max(drop, start_z - float(mouth_now[2]))
        return dict(finite=True, gap_m=max(gaps), drop_m=drop)

    held = run(True)
    opened = run(False)
    return dict(hold_gap_m=held["gap_m"], hold_finite=held["finite"],
                open_gap_m=opened["gap_m"], open_drop_m=opened["drop_m"],
                open_finite=opened["finite"],
                held=bool(held["finite"] and held["gap_m"] <= HOLD_LIMIT),
                released=bool(opened["finite"] and opened["drop_m"] >= DROP_LIMIT
                              and opened["gap_m"] >= DROP_LIMIT))


def ship_at(frame, y_of_x):
    x = -7.0 + SPEED * (frame / 60.0)
    x = min(x, 6.2)
    return x, y_of_x(x)


def place_robot(name, reefs, y_of_x, sole):
    """Stand H1 on the seabed with the hands at the payout, cable left as simulated."""
    import add_g1
    from pxr import Gf, Usd, UsdGeom
    source = OUT / f"{name}.usdc"
    dest = OUT / f"h1_{name}.usdc"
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
    robot = stage.DefinePrim(add_g1.ROBOT)
    relative = Path(__import__("os").path.relpath(add_g1.h1_usd(), dest.parent)).as_posix()
    robot.GetReferences().AddReference(relative)
    robot.GetVariantSet("Physics").SetVariantSelection("None")
    robot.GetVariantSet("Hands").SetVariantSelection("H1_Hands")
    stage.Load()
    add_g1.silence_physics(stage)
    frames = [int(frame) for frame in times]
    add_g1.walk(stage, frames)
    grip_z = CLEARANCE - 0.02 + sole + add_g1.CROUCH
    _hold_at(stage, frames, grip_z)
    from train_random_reefs import make_bed
    bed = make_bed(reefs)
    headings = []
    for frame in frames:
        x, y = ship_at(frame, y_of_x)
        ahead = ship_at(frame + 6, y_of_x)
        yaw = math.atan2(ahead[1] - y, ahead[0] - x)
        headings.append(yaw)
        root_x = x - 0.40 * math.cos(yaw)
        root_y = y - 0.40 * math.sin(yaw)
        root_z = bed(root_x, root_y) + 0.02 - sole - add_g1.CROUCH
        translate.Set(Gf.Vec3d(root_x, root_y, root_z), frame)
        orient.Set(Gf.Quatd(math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)), frame)
    camera = UsdGeom.Camera.Define(stage, "/World/H1Camera")
    camera.CreateFocalLengthAttr(28.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
    view = camera.AddTransformOp()
    for frame, yaw in zip(frames, headings):
        x, y = ship_at(frame, y_of_x)
        ground = bed(x, y) + 0.02
        eye = Gf.Vec3d(x - 2.8, y - 8.5, ground + 1.8)
        target = Gf.Vec3d(x, y, ground + 0.9)
        view.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse(), frame)
    layer.customLayerData = {"cameraSettings": {"boundCamera": "/OmniverseKit_Persp"}}
    layer.Save()
    return dest.relative_to(ROOT).as_posix()


def _hold_at(stage, frames, grip_z):
    """Aim both hands at the payout height instead of the standing chest grip."""
    import add_g1
    from pxr import Gf
    rest = {}
    centers = {}
    for side, grip_y in (("left", 0.05), ("right", -0.05)):
        for name in (f"{side}_shoulder_pitch_link", f"{side}_shoulder_roll_link",
                     f"{side}_shoulder_yaw_link", f"{side}_elbow_link", f"{side}_hand"):
            prim = stage.GetPrimAtPath(f"{add_g1.ROBOT}/{name}")
            rest[name] = add_g1._rest_pose(prim)
        centers[side] = (grip_y, add_g1._vec3(add_g1._center(stage.GetPrimAtPath(f"{add_g1.ROBOT}/{side}_hand"))))
    for frame in frames:
        for side, (grip_y, hand) in centers.items():
            pivot = rest[f"{side}_shoulder_pitch_link"][0]
            grip = Gf.Vec3d(0.40, grip_y, grip_z)
            rotation = Gf.Rotation()
            rotation.SetRotateInto(hand - pivot, grip - pivot)
            turn = rotation.GetQuat()
            for name in (f"{side}_shoulder_pitch_link", f"{side}_shoulder_roll_link",
                         f"{side}_shoulder_yaw_link", f"{side}_elbow_link", f"{side}_hand"):
                origin, orient = rest[name]
                add_g1._write_pose(
                    stage.GetPrimAtPath(f"{add_g1.ROBOT}/{name}"),
                    pivot + rotation.TransformDir(origin - pivot), turn * orient, frame)


def main():
    from train_target_volume_policy import configure_sdk
    configure_sdk()
    import add_g1
    add_g1.bootstrap()
    from train_random_reefs import evaluate, rollout, y_of_path
    import numpy as np
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    weights = tuple(summary["weights"])
    heldout = [tuple(tuple(point) for point in reefs) for reefs in
               [item["reefs"] for item in summary["heldout"]]]
    trained_acc, _reward, trained = evaluate(weights, heldout)
    straight_acc, _sreward, straight = evaluate((0.0, 0.0, 0.0, 0.0), heldout)
    print("accuracy", trained_acc, "straight", straight_acc, flush=True)
    grasp = grasp_test()
    print("grasp", grasp, flush=True)
    sole, _height = add_g1.foot_drop()
    scenes = []
    for index in (0, 1):
        reefs = heldout[index]
        walked = rollout(weights, reefs)
        scene = place_robot(f"seed_{2000 + index}", reefs, y_of_path(walked["path"]), sole)
        scenes.append(scene)
        print("robot", scene, flush=True)
    summary["grasp"] = grasp
    summary["robot_scenes"] = scenes
    summary["heldout_trained"] = trained_acc
    summary["heldout_straight"] = straight_acc
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    physics = summary.get("physics", [])
    lines = [
        "# 随机三块礁上的机器人",
        "",
        "每一代训练用的是重新抽的三块礁。下面这 30 张没有参与训练。策略只看前方哪一侧更高，然后自己让开。",
        "",
        f"- 训练后的策略：{trained_acc:.0%}（{sum(item['passed'] for item in trained)}/30），平均离礁 {sum(item['clearance'] for item in trained) / len(trained):.2f} m",
        f"- 不转向直走：{straight_acc:.0%}（{sum(item['passed'] for item in straight)}/30）",
        "",
        "机器人踩在这两张海底上，双手放在出缆的高度，脚在海底上。缆的位置是原来的物理铺设，没有再改到手里。",
        "",
    ]
    for scene in scenes:
        lines.append(f"- `{scene}`")
    lines.extend([
        "",
        "抓住缆是另一次物理测试。掌心和缆之间有一个固定关节，锚点用这一节当时的中心，不是写死的偏移。手里没有任何别的点被钉住。手在 2 秒里向前、向旁边移动。",
        "",
        f"- 关节合上：这一节离掌心最远 {grasp['hold_gap_m']:.3f} m，{'在 2 cm 以内' if grasp['held'] else '没有握住'}。",
        f"- 关节松开：这一节下落 {grasp['open_drop_m']:.3f} m，离原来的掌心 {grasp['open_gap_m']:.3f} m，{'松开后掉下去了' if grasp['released'] else '松开后没有明显掉下'}。",
        "",
    ])
    for item in physics:
        lines.append(
            f"- 同一张海底的缆：离礁 {item['cable_clearance_m']:.2f} m，弯曲半径 {item['cable_radius_m']:.2f} m，"
            f"{'过' if item['cable_passed'] else '弯曲半径还不到 1.5 m'}。")
    lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
