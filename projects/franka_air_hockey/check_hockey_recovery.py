"""Compare the deployed rail defense and the rear-puck rescue using paired RGB/PhysX fixtures."""
import argparse
import hashlib
import json
from pathlib import Path

# x, y, vx, vy of puck, then x and y of mallet in metres; mirror each fixture in y.
DEV = [
    ("rest", .400, .018, 0., 0., .484, .020),
    ("rolling", .408, .065, -.105, -.022, .481, .047),
    ("deep", .327, .090, -.055, -.018, .402, .062),
]
CHECK = [
    ("rest", .416, .016, 0., 0., .488, .028),
    ("rolling", .403, .058, -.095, .020, .478, .050),
    ("deep", .334, .088, -.046, -.025, .402, .077),
    ("fast", .354, .049, -.44, -.046, .440, .028),
    ("center_control", .699, .038, -.485, .012, .387, 0.),
    ("rail_control", .685, .186, -.78, .095, .387, 0.),
]


def run_case(g, case, sign):
    import numpy as np
    from hockey_match import DT, HEIGHT, TOOL, position
    from panda_ik import fk, ik

    name, x, y, vx, vy, mx, my = case
    rear = not name.endswith("_control")
    g.restart()
    g.serve()
    for _ in range(16):
        g.q = ik(g.q, np.array([mx, sign*my, HEIGHT]), 0., TOOL)
    g.targets[0, g.order] = g.q
    g.arm.set_dof_positions(g.targets, g.index)
    g.arm.set_dof_position_targets(g.targets, g.index)
    g.aim = sign*my
    g.puck.set_transforms(position(x, sign*y, .1062), g.index)
    for _ in range(24):
        g.world.step(render=False)
    g.detector.capture(renders=5)
    def mallet():
        hand = fk(g.arm.get_dof_positions()[0, g.order])[0]["panda_hand"]
        return (hand[:3, 3] + TOOL*hand[:3, 2])[:2]
    start_m = mallet()
    start_p = g.puck.get_transforms()[0, :2].copy()
    assert np.linalg.norm(start_m-[mx, sign*my]) < .006
    assert np.linalg.norm(start_p-[x, sign*y]) < .003 and np.linalg.norm(start_p-start_m) > .056
    if rear:
        # Begin at the retraction portion of the ordinary forehand.
        g.swing_elapsed = .29
    g.puck.set_velocities(np.array([[vx, sign*vy, 0,0,0,0]], np.float32), g.index)
    touches, samples = [], []
    crossed = False
    for tick in range(720):
        previous = g.hit_counts.copy()
        previous_x = float(g.puck.get_transforms()[0,0])
        g.step()
        disk = g.puck.get_transforms()[0,:3]
        dx = float(g.puck.get_velocities()[0,0])
        assert np.isfinite(disk).all() and np.isfinite(dx)
        if previous != g.hit_counts:
            touches.append(dict(t=tick+1, who="+".join(n for n,a,b in zip(("orange","blue"),previous,g.hit_counts) if a!=b),
                                vx=dx, before_return=not crossed))
        if tick%24==0:
            samples.append(dict(t=tick+1, p=disk[:2].tolist(), m=mallet().tolist(),
                                rgb=None if g.observation is None else g.observation.tolist(),
                                mode=getattr(g,"rescue_mode",None), rail=g.rail_mode))
        if (touches and touches[-1]["who"]=="blue" and previous_x<.565<=disk[0] and dx>.05
                and .097<disk[2]<.132 and abs(disk[1])<.224):
            crossed = True
        if g.phase != "live":
            break
    conceded = bool(g.scores[0])
    return dict(case=name, side=sign, initial_p=start_p.tolist(), initial_m=start_m.tolist(),
                returned=bool(crossed), conceded=conceded, own_goal=bool(conceded and touches and touches[-1]["who"]=="blue"),
                backward_contact=any(c["who"]=="blue" and c["vx"]<-.05 and c["before_return"] for c in touches),
                end=g.phase, seconds=(tick+1)*DT, touches=touches, samples=samples)


def run(args):
    from hockey_guard import RailGuardMatch, load_guard
    from hockey_learning import read_profile
    src = Path(__file__).resolve().parent
    opponent = RailGuardMatch
    if args.role=="rescue":
        from hockey_recovery import RescueMatch
        opponent = RescueMatch
    g = opponent.from_checkpoint(src/"hockey_vision_policy.json")
    defaults = read_profile(src/"hockey_point_policy.json")
    defaults.update(load_guard(src/"hockey_serve_policy.json"))
    g.configure(defaults)
    cases = DEV if args.split=="dev" else CHECK
    names = ["check_hockey_recovery.py","hockey_guard.py","hockey_match.py","hockey_vision.py","hockey_tactics.py",
             "panda_ik.py","hockey_camera.py","hockey_vision_policy.json"]
    if args.role=="rescue":
        names.append("hockey_recovery.py")
    settings = dict(role=args.role, split=args.split, fixtures=cases, max_s=3, physics_hz=240,
                    sha256={n:hashlib.sha256((src/n).read_bytes()).hexdigest() for n in names})
    (args.out/"protocol.json").write_text(json.dumps(settings,indent=2), encoding="utf8")
    with (args.out/"shots.jsonl").open("x",encoding="utf8", buffering=1) as f:
        for case in cases:
            for side in (-1,1):
                r = run_case(g,case,side)
                f.write(json.dumps(r, allow_nan=False)+"\n")
                print(case[0],side,r["returned"],r["conceded"],r["backward_contact"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=("rail","rescue"),required=True)
    p.add_argument("--split",choices=("dev","check"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"width":640,"height":360,"renderer":"RayTracedLighting","extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx","--/app/asyncRendering=false",
        "--/app/hydraEngine/waitIdle=true","--/app/updateOrder/checkForHydraRenderComplete=1000"]})
    status=0
    try:
        run(args)
    except Exception:
        import traceback
        traceback.print_exc()
        status=1
    finally:
        app.close(exit_code=status)
