"""Paired, camera-driven fast-defense drills on the playable PhysX rink."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path


def fixtures(split):
    from check_hockey_recovery import CHECK
    if split == "replay":
        return [("original", CHECK[3], side) for side in (-1, 1)]
    count = {"train": 2, "validation": 6, "test": 8}[split]
    rng = random.Random({"train": 302071, "validation": 302083, "test": 302099}[split])
    rows = []
    for i in range(count):
        # The first family starts after the disk passed the striker; the second
        # starts before the pass, with time to see a dangerous approaching shot.
        x = rng.uniform(.347, .41)
        y = rng.uniform(.035, .10)
        speed = rng.uniform(.34, .65)
        end_y = rng.uniform(.016, .082)
        vy = (end_y-y)*speed/(x-.218)
        rear = ("rear_fast", x, y, -speed, vy, x+rng.uniform(.072,.092), y-rng.uniform(.018,.075))
        x = rng.uniform(.51,.66)
        y = rng.uniform(.075,.16)
        end_y = rng.uniform(.02,.081)
        speed = rng.uniform(.64,1.12)
        approach = ("approach_control", x, y, -speed, (end_y-y)*speed/(x-.218),
                    rng.uniform(.37,.424), -rng.uniform(.015,.085))
        if i % 2 == 0:
            ordinary = ("center_control",rng.uniform(.65,.72),rng.uniform(.015,.065),
                        -rng.uniform(.37,.52),rng.uniform(-.035,.035),.387,0.)
        else:
            ordinary = ("rail_control",rng.uniform(.66,.71),rng.uniform(.176,.194),
                        -rng.uniform(.68,.85),rng.uniform(.055,.11),.387,0.)
        for group, case in (("rear_fast",rear),("approach_fast",approach),("ordinary",ordinary)):
            for sign in (-1,1):
                rows.append((group,case,sign))
    if split in ("validation", "test"):
        for slow in CHECK[:3]:
            for sign in (-1, 1):
                rows.append(("slow_regression",slow,sign))
    return rows


def simulate(args):
    import numpy as np
    from check_hockey_recovery import run_case
    from hockey_guard import load_guard
    from hockey_learning import read_profile
    from hockey_match import DT, TOOL
    from hockey_recovery import RescueMatch
    from panda_ik import fk
    if args.horizon:
        if args.candidate_dir:
            sys.path.insert(0, str(args.candidate_dir.resolve()))
        from hockey_fast_defense import FastDefenseMatch
        engine = FastDefenseMatch
    else:
        engine = RescueMatch
    game = engine.from_checkpoint(args.source / "hockey_vision_policy.json")
    if args.horizon:
        game.fast_horizon_s = args.horizon
    defaults = read_profile(args.source / "hockey_point_policy.json")
    defaults.update(load_guard(args.source / "hockey_serve_policy.json"))
    game.configure(defaults)
    cases = fixtures(args.split)
    sources = [Path(__file__), *(args.source / name for name in (
        "hockey_match.py","panda_ik.py","hockey_guard.py","hockey_learning.py","hockey_recovery.py",
        "hockey_vision.py","hockey_camera.py","hockey_tactics.py","hockey_track_fit.py",
        "check_hockey_recovery.py","hockey_vision_policy.json","hockey_serve_policy.json","hockey_point_policy.json"))]
    if args.horizon:
        sources.append(Path(sys.modules["hockey_fast_defense"].__file__))
    protocol = {"split":args.split, "horizon_s":args.horizon, "cases":cases,
                "max_physics_seconds":3, "physics_hz":240, "camera_hz":30,
                "sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (args.out/"protocol.json").write_text(json.dumps(protocol,indent=2),"utf8")
    original_step = game.step
    with (args.out/"shots.jsonl").open("x",encoding="utf8",buffering=1) as journal:
        for index,(group,case,sign) in enumerate(cases):
            started=time.perf_counter()
            control=[]
            def measure_step():
                tick=game.round_steps
                original_step()
                if tick % 4:
                    return
                angles=game.arm.get_dof_positions()[0,game.order]
                hand=fk(angles)[0]["panda_hand"]
                mallet=hand[:3,3]+TOOL*hand[:3,2]
                obs=game.observation
                state=game.puck.get_transforms()[0]
                control.append(dict(tick=tick,xy=state[:2].tolist(), mallet=mallet[:2].tolist(),
                                    rgb=None if obs is None or game.sample_tick!=tick else obs.tolist(),
                                    rear=game.rescue_mode, fast=getattr(game,"fast_target",None),
                                    status=game.tracking_status))
            game.step=measure_step
            result=run_case(game,case,sign)
            game.step=original_step
            if game.dead_reason=="Invalid puck state":
                raise ValueError("Nonfinite physics state")
            result.update(index=index,group=group,seconds_wall=time.perf_counter()-started,
                          first_rgb_s=next((c["tick"]*DT for c in control if c["rgb"] is not None),None),
                          first_defense_s=next((c["tick"]*DT for c in control if c["rear"] or c["fast"] or c["status"].startswith("Rail defense:")), None),
                          stop_reason=game.dead_reason if game.phase=="dead" else game.phase,
                          fast_steps=sum(c["fast"] is not None for c in control), control=control)
            journal.write(json.dumps(result,allow_nan=False)+"\n")
            print(index,group,sign,"returned",result["returned"],"conceded",result["conceded"],flush=True)
    (args.out/"complete.json").write_text(json.dumps({"shots":len(cases)}),"utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--split",choices=("replay","train","validation","test"),required=True)
    parser.add_argument("--candidate-dir",type=Path)
    parser.add_argument("--horizon",type=float,default=0.)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.source=args.source.resolve()
    sys.path.insert(1,str(args.source))
    args.out.mkdir(parents=True,exist_ok=False)
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"width":640,"height":360,"renderer":"RayTracedLighting","extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx","--/app/asyncRendering=false",
        "--/app/hydraEngine/waitIdle=true","--/app/updateOrder/checkForHydraRenderComplete=1000"]})
    status=0
    try:
        simulate(args)
    except Exception:
        import traceback
        traceback.print_exc()
        status=1
    finally:
        app.close(exit_code=status)
