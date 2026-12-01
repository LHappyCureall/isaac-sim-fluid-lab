"""Paired RGB/PhysX checks of incoming rail shots and loose pucks behind the striker."""
import argparse
import hashlib
import json
import time
from pathlib import Path


# (x, |y|, vx, vy toward the nearest wall), metres and metres/second.
CASES = {
    "development": [
        ("rail", .685, .197, -.63, .008), ("fast_rail", .665, .181, -.90, .12),
        ("loose", .320, .174, -.038, .018), ("corner", .353, .190, -.24, .034),
        ("center", .69, .031, -.46, .012),
    ],
    "check": [
        ("rail", .704, .194, -.55, .015), ("fast_rail", .690, .183, -.81, .091),
        ("fast_counter", .635, .201, -1.18, -.030), ("deep_counter", .327, .170, -.36, -.062),
        ("loose", .336, .162, -.032, .012), ("corner", .348, .185, -.215, .048),
        ("bank", .694, .148, -.58, .245), ("center", .707, .048, -.49, -.027),
    ],
}


def trial(game, case, sign):
    import numpy as np
    from hockey_match import DT, HEIGHT, TOOL, position
    from panda_ik import ik

    name, x, y, vx, vy = case
    game.restart()
    game.serve()
    if name == "deep_counter":
        # The striker is already at the side when a shot slips behind it.
        for _ in range(16):
            game.q = ik(game.q, np.array([.389, sign*.17, HEIGHT]), 0., TOOL)
        game.targets[0, game.order] = game.q
        game.arm.set_dof_positions(game.targets, game.index)
        game.arm.set_dof_position_targets(game.targets, game.index)
        game.aim = sign*.17
    game.puck.set_transforms(position(x, sign*y, .1062), game.index)
    for _ in range(20):
        game.world.step(render=False)
    game.detector.capture(renders=5)
    game.puck.set_velocities(np.array([[vx, sign*vy, 0, 0, 0, 0]], np.float32), game.index)
    last_touch = None
    contacts = []
    samples = []
    first_return = None
    start = time.perf_counter()
    for _ in range(960):
        before = game.hit_counts.copy()
        previous_x = float(game.puck.get_transforms()[0, 0])
        game.step()
        px, py, pz = map(float, game.puck.get_transforms()[0, :3])
        dx = float(game.puck.get_velocities()[0, 0])
        if game.round_steps % 24 == 1:
            samples.append(dict(tick=game.round_steps, xy=[px,py], rgb=game.observation.tolist()
                                if game.observation is not None else None, mode=getattr(game,"rail_mode",None)))
        new = [a for a, h, b in zip(("player","Franka"), game.hit_counts, before) if h>b]
        if new:
            last_touch = "+".join(new)
            contacts.append(dict(tick=game.round_steps, by=last_touch, xy=[px, py], vx=dx))
        if (first_return is None and last_touch=="Franka" and previous_x < .565 <= px
                and dx > .05 and abs(py) < .224 and .097 < pz < .132):
            first_return = game.round_steps
        if game.phase != "live":
            break
    conceded = game.scores[0] > 0
    outcome = "time_limit" if game.phase=="live" else game.phase
    game.finish_point("timeout")
    return dict(case=name, side=sign, initial=[x, sign*y, vx, sign*vy],
                first_return_tick=first_return, conceded=conceded, own_goal=conceded and last_touch=="Franka",
                outcome=outcome, last_touch=last_touch, contacts=contacts, samples=samples,
                physical_s=game.round_steps*DT, wall_s=time.perf_counter()-start)


def run(args):
    from hockey_guard import GuardMatch, RailGuardMatch, load_guard
    from hockey_learning import read_profile

    src = Path(__file__).resolve().parent
    opponent = GuardMatch if args.role == "original" else RailGuardMatch
    game = opponent.from_checkpoint(src/"hockey_vision_policy.json")
    defaults = read_profile(src/"hockey_point_policy.json")
    defaults.update(load_guard(src/"hockey_serve_policy.json"))
    game.configure(defaults)
    sources = ["check_hockey_rails.py","hockey_guard.py","hockey_vision.py","hockey_match.py","hockey_tactics.py",
               "hockey_vision_policy.json", "hockey_point_policy.json", "hockey_serve_policy.json"]
    metadata = dict(role=args.role, split=args.split, fixtures=CASES[args.split], max_s=4, physics_hz=240,
                    sources={s:hashlib.sha256((src/s).read_bytes()).hexdigest() for s in sources})
    (args.out/"protocol.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    rows = []
    with (args.out/"shots.jsonl").open("x", encoding="utf8", buffering=1) as f:
        for case in CASES[args.split]:
            for sign in (-1, 1):
                row = trial(game, case, sign)
                print(case[0],sign,row["outcome"],row["first_return_tick"],row["own_goal"],flush=True)
                f.write(json.dumps(row,allow_nan=False)+"\n")
                rows.append(row)
    summary = dict(trials=len(rows), returns=sum(r["first_return_tick"] is not None for r in rows),
                   conceded=sum(r["conceded"] for r in rows), own_goals=sum(r["own_goal"] for r in rows))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("original","rail_defense"), required=True)
    parser.add_argument("--split", choices=CASES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp
    app = SimulationApp({"headless":True,"width":640,"height":360,"renderer":"RayTracedLighting",
                         "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                                       "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
                                       "--/app/asyncRendering=false","--/app/hydraEngine/waitIdle=true",
                                       "--/app/updateOrder/checkForHydraRenderComplete=1000"]})
    status = 0
    try:
        run(args)
    except Exception:
        import traceback
        traceback.print_exc()
        status = 1
    finally:
        app.close(exit_code=status)
