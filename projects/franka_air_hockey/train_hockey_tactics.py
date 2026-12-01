"""Bounded goal-scoring experiment against a delayed scripted goalkeeper."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

from hockey_learning import ACTIONS, BASE, CONTEXTS


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n",encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(seed, count):
    rng = random.Random(seed)
    cases = []
    for i in range(count):
        sign = (-1,1)[(i//2)%2]
        kind = ("serve","direct","bank","direct")[i%4]
        if kind == "bank":
            y = sign*rng.uniform(.11,.15)
            vy = sign*rng.uniform(.33,.40)
        else:
            y = rng.uniform(-.12,.12)
            vy = rng.uniform(-.13,.13)
        cases.append(dict(id=i,kind=kind,x=rng.uniform(.692,.724),y=y,
                          vx=-rng.uniform(.36,.56),vy=vy,serve_y=rng.uniform(-.04,.04),
                          guard_y=rng.uniform(-.10,.10),guard_gain=rng.uniform(.45,.85),lag_ticks=rng.choice([16,24,32])))
    return cases


def summarize(rows):
    return dict(points=len(rows),wins=sum(r["outcome"]=="win" for r in rows),
                losses=sum(r["outcome"]=="loss" for r in rows),
                timeouts=sum(r["outcome"]=="timeout" for r in rows),
                dead=sum(r["outcome"]=="dead" for r in rows),
                returns=sum(r["returned"] for r in rows),
                robot_contacts=sum(r["contacts"][1] for r in rows))


def performance(rows):
    s=summarize(rows)
    return (s["wins"]-s["losses"],s["wins"],s["returns"])


def run_case(game, out, split, role, policy, case):
    import numpy as np
    from hockey_match import DT, HEIGHT, position
    game.defaults = policy
    game.restart()
    if case["kind"]=="serve":
        game.robot_serve(case["serve_y"])
    else:
        game.serve()
        game.puck.set_transforms(position(case["x"],case["y"],.1062),game.index)
    game.player_xy[:] = [.80,case["guard_y"]]
    initial_player=position(*game.player_xy,HEIGHT)
    game.player.set_transforms(initial_player,game.index)
    game.player.set_kinematic_targets(initial_player,game.index)
    game._sync_player_display()
    for _ in range(20):
        game.world.step(render=False)
    game.detector.capture(renders=5)
    if case["kind"]!="serve":
        game.puck.set_velocities(np.array([[case["vx"],case["vy"],0,0,0,0]],np.float32),game.index)
    aim=case["guard_y"]
    advance=0
    start=time.perf_counter()
    for tick in range(720):
        if tick%case["lag_ticks"]==0:
            x,y=game.puck.get_transforms()[0,:2]
            vx=game.puck.get_velocities()[0,0]
            aim=float(np.clip(case["guard_y"]+case["guard_gain"]*y,-.18,.18))
            advance=1 if x>.685 and vx>=-.01 else -1 if game.player_xy[0]<.795 else 0
        delta=aim-game.player_xy[1]
        game.step(advance, int(np.sign(delta)) if abs(delta)>.009 else 0)
        if not game.point_open:
            break
    game.finish_point("timeout")
    row=dict(game.last_point,split=split,role=role,case=case["id"],kind=case["kind"],wall_s=time.perf_counter()-start)
    with (out/"points.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(row,allow_nan=False)+"\n")
    print(split,role,case["id"],row["outcome"],flush=True)
    return row


def experiment(out, groups):
    from hockey_tactics import TacticalMatch
    game=TacticalMatch.from_checkpoint(Path(__file__).with_name("hockey_vision_policy.json"))
    baseline=dict.fromkeys(CONTEXTS,BASE)
    training=[]
    for action in ACTIONS:
        for case in groups["train"]:
            training.append(run_case(game,out,"train",action,dict.fromkeys(CONTEXTS,action),case))
    # Pooled outcomes break sparse context ties. Count goal difference first.
    def action_key(a, ctx):
        pool=[r for r in training if r["role"]==a]
        local=[r for r in pool if r["context"]==ctx]
        # Fixed nominal fixtures may be missed by the tracker. Estimate rates with
        # a pooled prior rather than preferring a smaller group of valid observations.
        p=summarize(pool)
        l=summarize(local)
        prior=(p["wins"]-p["losses"])/len(pool)
        return ((l["wins"]-l["losses"]+3*prior)/(len(local)+3),performance(pool),a==BASE)
    candidate={ctx:max(ACTIONS,key=lambda a:action_key(a,ctx)) for ctx in CONTEXTS}
    rows={}
    for split in ("validation","test"):
        if split=="test":
            recommended="candidate" if performance(rows["validation"]["candidate"])>performance(rows["validation"]["baseline"]) else "baseline"
            frozen={"schema":"hockey_point_tactics_v1","defaults":candidate if recommended=="candidate" else baseline,
                    "candidate":candidate,"validation_choice":recommended,"protocol_sha256":sha(out/"protocol.json")}
            save(out/"frozen.json",frozen)
            frozen_sha=sha(out/"frozen.json")
        rows[split]={}
        for role, policy in (("baseline",baseline),("candidate",candidate)):
            rows[split][role]=[run_case(game,out,split,role,policy,case) for case in groups[split]]
    assert sha(out/"frozen.json")==frozen_sha
    v=rows["test"]
    c=summarize(v["candidate"]); b=summarize(v["baseline"])
    accept=(recommended=="candidate" and c["wins"]>b["wins"] and c["losses"]<=b["losses"] and c["returns"]>=b["returns"])
    summary={"schema":1,"seed_by_split":SEEDS,"train":{a:summarize([r for r in training if r["role"]==a]) for a in ACTIONS},
             "candidate":candidate,"validation_choice":recommended,"frozen_sha256":frozen_sha,"promoted":accept,
             "goalkeeper":"scripted","timeout_s":3.0,
             "validation":{k:summarize(r) for k,r in rows["validation"].items()},
             "test":{k:summarize(r) for k,r in v.items()},
             "test_by_kind":{k:{kind:summarize([r for r in rlist if r["kind"]==kind]) for kind in ("serve","direct","bank")} for k,rlist in v.items()},
             "seconds":{"physics":sum(r["physics_s"] for r in training+[e for s in rows.values() for rs in s.values() for e in rs]),
                        "wall_in_points":sum(r["wall_s"] for r in training+[e for s in rows.values() for rs in s.values() for e in rs])}}
    save(out/"summary.json",summary)
    save(out/"hockey_point_policy.json",{"schema":"hockey_point_tactics_v1","defaults":candidate if accept else baseline,
        "simulation_candidate_promoted":accept,"study_protocol_sha256":frozen["protocol_sha256"]})


SEEDS={"train":618051,"validation":618052,"test":618053}
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    out=parser.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    groups={k:fixtures(seed,12 if k=="test" else 8) for k,seed in SEEDS.items()}
    src=Path(__file__).parent
    save(out/"protocol.json",{"fixtures":groups,"seed_by_split":SEEDS,"actions":ACTIONS,"max_ticks":720,"physics_hz":240,
         "selection":"training pooled/context goal difference; validation net goals, wins, returns, baseline wins ties",
         "release":"validation chose candidate; on unseen tests more wins, no more losses, no fewer returns",
         "source_sha256":{p:sha(src/p) for p in ("train_hockey_tactics.py","hockey_learning.py","hockey_tactics.py",
         "hockey_match.py","hockey_vision.py","hockey_camera.py","panda_ik.py","hockey_track_fit.py","hockey_vision_policy.json")}})
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"width":640,"height":360,"renderer":"RayTracedLighting","extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx","--/app/asyncRendering=false",
        "--/app/hydraEngine/waitIdle=true","--/app/updateOrder/checkForHydraRenderComplete=1000"]})
    status=0
    try:
        experiment(out,groups)
    except Exception:
        import traceback
        traceback.print_exc()
        status=1
    finally:
        app.close(exit_code=status)
