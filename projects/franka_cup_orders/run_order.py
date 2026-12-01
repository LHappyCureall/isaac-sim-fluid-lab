"""Run a three-cup pick-and-place order in a standalone Isaac Sim window."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
SETTLE_SPEED = .015
MAX_TILT = 5.
SLOT_RADIUS = .008


def run(app, args, jaw_mm, trace):
    import omni.physics.tensors as tensors
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.utils.viewports import set_camera_view
    from scipy.spatial.transform import Rotation

    from cup_scene import BENCH, DT
    from order_scene import IDS, OrderScene, PADS, SLOTS, scan_pads
    from panda_ik import ik, joint_names, qhome, vel

    world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1 / 30,
                  backend="numpy", device="cpu")
    ctx = omni.usd.get_context()
    stage = ctx.get_stage()
    scene = OrderScene(stage)
    scene.add_cups(args.layout, np.random.default_rng(args.seed))
    base_path, fingers = scene.robot()
    if not args.headless:
        set_camera_view([.96, -.76, .72], [.45, 0., .15])
    world.reset()
    physics = tensors.create_simulation_view("numpy", backend="physx", stage_id=ctx.get_stage_id())
    physics.set_subspace_roots("/")
    arm = physics.create_articulation_view(base_path)
    cups = {n: physics.create_rigid_body_view("/World/Cup" + n) for n in IDS}
    contacts = {n: physics.create_rigid_contact_view("/World/Cup" + n, fingers) for n in IDS}
    if arm.count != 1 or any(c.count != 1 for c in cups.values()):
        raise RuntimeError("Expected one arm and three independent cup bodies")
    indices = np.array([0], dtype=np.uint32)
    dofs = [list(arm.shared_metatype.dof_names).index(n) for n in joint_names]
    low = BENCH + .031
    high = low + .095
    target = np.array([.35, -.01, high + .12])
    jaw = .04
    q = qhome.copy()
    for _ in range(12):
        q = ik(q, target, 0., .100)
    q[7:] = jaw
    commands = arm.get_dof_positions().copy()
    commands[0, dofs] = q
    arm.set_dof_positions(commands, indices)
    arm.set_dof_velocities(np.zeros_like(commands), indices)
    arm.set_dof_position_targets(commands, indices)
    frame = 0

    def sample(n):
        pose = cups[n].get_transforms()[0]
        linear = cups[n].get_velocities()[0, :3]
        normals = contacts[n].get_normal_contact_force_matrix(DT).reshape(2, 3)
        if not all(np.isfinite(a).all() for a in (pose, linear, normals)):
            raise ValueError("Non-finite PhysX body or contact state")
        up = Rotation.from_quat(pose[3:]).as_matrix()[2, 2]
        return dict(xyz_m=pose[:3].tolist(), tilt_deg=float(np.degrees(np.arccos(np.clip(up, -1., 1.)))),
                    speed_m_s=float(np.linalg.norm(linear)), finger_n=np.linalg.norm(normals, axis=1).tolist())

    def move(name, phase, seconds, end=None, grip=None):
        nonlocal target, jaw, frame
        end = target if end is None else np.asarray(end, dtype=float)
        grip = jaw if grip is None else grip
        steps = round(seconds / DT)
        samples = []
        for step in range(1, steps + 1):
            if not app.is_running():
                raise InterruptedError("Simulation closed")
            fraction = step / steps
            u = fraction * fraction * (3. - 2. * fraction)
            if frame % 3 == 0:
                ref = ik(q, target + (end - target) * u, 0., .100)
                ref[7:] = jaw + (grip - jaw) * u
                q[:] += np.clip(ref - q, -vel * 3 * DT * .80, vel * 3 * DT * .80)
                commands[0, dofs] = q
                arm.set_dof_position_targets(commands, indices)
            world.step(render=False)
            frame += 1
            if not args.headless and frame % 4 == 0:
                world.render()
            if name and (frame % 6 == 0 or step == steps):
                state = sample(name)
                samples.append(state)
                trace.write(json.dumps(dict(step=frame, cup=name, phase=phase, **state), allow_nan=False) + "\n")
        target, jaw = end.copy(), grip
        return samples

    def placed(n, s):
        return (np.linalg.norm(np.asarray(s["xyz_m"][:2]) - SLOTS[n]) <= SLOT_RADIUS
                and abs(s["xyz_m"][2] - BENCH - .004) <= .004 and s["tilt_deg"] <= MAX_TILT
                and s["speed_m_s"] <= SETTLE_SPEED and max(s["finger_n"]) < .02)

    move(None, "start", .35)
    layout, counts = scan_pads(stage, world, args.out)
    print("RGB scan:", layout, flush=True)
    measurements = {}
    if sorted(layout) == list(IDS):
        for n in args.sequence:
            pick, slot = PADS[layout.index(n)], SLOTS[n]
            move(n, "over_pick", 1.15, [*pick, high])
            move(n, "descend", 1.0, [*pick, low])
            move(n, "grasp", .45, grip=jaw_mm / 1000.)
            move(n, "lift", .85, [*pick, high])
            carry = move(n, "carry_to_slot", 1.75, [*slot, high])
            move(n, "lower", 1., [*slot, low + .004])
            move(n, "release", .4, grip=.04)
            move(n, "retreat", .8, [*slot, high])
            settled = move(n, "settle", .60)
            lift = min(s["xyz_m"][2] - BENCH for s in carry)
            bilateral = sum(min(s["finger_n"]) > .02 for s in carry) / len(carry)
            measurements[n] = dict(min_carry_lift_mm=lift * 1000., bilateral_fraction=bilateral,
                                   carry_ok=bool(lift >= .050 and bilateral >= .80),
                                   stable_after_release=all(placed(n, s) for s in settled))
            print("Placed", n, measurements[n], flush=True)
    final = {n: sample(n) for n in IDS}
    for n, m in measurements.items():
        m["final_slot_error_mm"] = float(np.linalg.norm(np.asarray(final[n]["xyz_m"][:2]) - SLOTS[n]) * 1000.)
        m["final_slot_ok"] = bool(placed(n, final[n]))
    particle_systems = [str(p.GetPath()) for p in stage.Traverse() if p.GetTypeName() == "PhysxParticleSystem"]
    equipment = [n for n in ("Hopper", "Gate", "LeftGate", "Water") if stage.GetPrimAtPath("/World/" + n)]
    passed = (layout == args.layout and len(measurements) == len(IDS) and not particle_systems and not equipment
              and all(m["carry_ok"] and m["stable_after_release"] and m["final_slot_ok"] for m in measurements.values()))
    return dict(kind="three_empty_cup_transport_v1", seed=args.seed, sequence=args.sequence, layout=args.layout,
                camera_layout=layout, rgb_counts=counts, jaw_mm=jaw_mm, cups=measurements, final=final,
                steps=frame, physics_s=frame * DT, particle_systems=particle_systems, dispenser_prims=equipment,
                passed=bool(passed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=12121)
    p.add_argument("--layout", default="BCA", help="Left-to-right pickup positions")
    p.add_argument("--sequence", default="ABC", help="Cup processing order")
    p.add_argument("--out", type=Path)
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()
    if any(sorted(s) != list("ABC") for s in (args.layout, args.sequence)):
        p.error("Layout and sequence must each contain A, B and C once")
    sdk = Path(os.environ["ISAAC_PATH"])
    for name in ("franka_air_hockey", "franka_cup_cell"):
        folder = HERE.parent / name
        if not folder.is_dir():
            folder = sdk / "projects" / name
        sys.path.insert(0, str(folder))
        if name == "franka_cup_cell":
            policy = json.loads((folder / "policy.json").read_text(encoding="utf8"))
            if policy["kind"] != "cup_cell_contact_grip_v1" or not 1 <= policy["jaw_mm"] <= 39:
                raise ValueError("Invalid contact-grip policy")
            jaw_mm = policy["jaw_mm"]
    args.out = args.out or sdk / "droplet_out/franka_cup_transport" / datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")
    args.out.mkdir(exist_ok=False, parents=True)
    from isaacsim import SimulationApp
    started = time.monotonic()
    app = SimulationApp({"headless": args.headless, "width": 960, "height": 640, "renderer": "RayTracedLighting",
                         "extra_args": ["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                                        "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    code = 0
    try:
        with (args.out / "trace.jsonl").open("x", encoding="utf8") as trace:
            result = run(app, args, jaw_mm, trace)
        result.update(completed_utc=datetime.now(timezone.utc).isoformat(), wall_s=round(time.monotonic() - started, 2),
                      source_sha256={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                                     for name in ("run_order.py", "order_scene.py")})
        (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print("Order passed:", result["passed"], flush=True)
        if not args.headless:
            while app.is_running():
                app.update()
        code = 0 if result["passed"] else 2
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
