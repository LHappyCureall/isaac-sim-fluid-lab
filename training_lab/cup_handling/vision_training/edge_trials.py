"""Calibrate camera clearance and approach deadband on edge cases; paired fresh-order testing."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SDK = Path(os.environ["ISAAC_PATH"])
for project_name in ("franka_air_hockey","franka_cup_cell","franka_cup_orders"):
    sys.path.append(str(PROJECT/"projects"/project_name))

from adaptive_regrasp import save,read,digest,append,training_lock,utc
from random_orders import fixture

ORIGINAL = 975000000004
DEFAULT_SEED = 982430000000
ROOT = SDK/"training_lab/runs/cup_handling/edge_recovery"
BASE = HERE/"models/regrasp_candidate_20261202.json"


def model(base,clear,threshold):
    return dict(base,clear_stock_view=clear,threshold_mm=threshold)


def orders(start, counts):
    return [fixture(start+i,n) for i,n in enumerate(counts)]


def edge_orders(start):
    # Choose only by starting geometry. Three left edge, two right edge, two Y edge.
    batches = {"left":[], "right":[], "y":[]}
    quota = {"left":3, "right":2, "y":2}
    for i in range(2500):
        c = fixture(start+i,3)
        if c["layout"] != "near_edge":
            continue
        x,y = c["xy"][c["sequence"][0]]
        side = "left" if x < .302 else "right" if x > .618 else "y"
        if len(batches[side]) < quota[side]:
            batches[side].append(c)
        if all(len(batches[s]) == quota[s] for s in quota):
            return [c for values in batches.values() for c in values]
    raise ValueError("Insufficient edge layouts")


def measure(cell,case,camera,retry,policy,role,split,path):
    start=time.monotonic()
    row=cell.order(case,camera,retry,policy)
    row.update(role=role,split=split,wall_s=time.monotonic()-start)
    append(path,row)
    print(split,role,case["seed"],case["sequence"],row["passed"],row["placed"],row["knocked"],flush=True)
    return row


def totals(rows):
    for r in rows:
        landed=sum(c["carry_ok"] and c["stable"] and c["final_ok"] for c in r["cups"].values())
        if landed!=r["placed"] or r["passed"]!=(landed==r["case"]["count"] and not r["knocked"]):
            raise ValueError("Invalid completion evidence")
        if not (np.isfinite(r["physics_s"]) and np.isfinite(r["wall_s"]) and r["physics_s"]>0 and r["wall_s"]>0):
            raise ValueError("Invalid timing")
    return dict(orders=len(rows),pass_orders=sum(r["passed"] for r in rows),tip_orders=sum(bool(r["knocked"]) for r in rows),
                tipped_cups=sum(len(r["knocked"]) for r in rows),placed=sum(r["placed"] for r in rows),
                requested=sum(r["case"]["count"] for r in rows),mean_physics_s=round(np.mean([r["physics_s"] for r in rows]),3),
                mean_wall_s=round(np.mean([r["wall_s"] for r in rows]),3))


def gain(a,b):
    return (a["pass_orders"] >= b["pass_orders"] and a["tip_orders"] <= b["tip_orders"]
            and a["tipped_cups"] <= b["tipped_cups"] and a["placed"] >= b["placed"]
            and (a["pass_orders"] > b["pass_orders"] or a["tip_orders"] < b["tip_orders"]))


def evaluate(cell,camera,retry,base,candidate,cases,split,out):
    groups={"baseline":[],"candidate":[]}
    for i,c in enumerate(cases):
        for role in (("baseline","candidate") if i%2==0 else ("candidate","baseline")):
            groups[role].append(measure(cell,c,camera,retry,base if role=="baseline" else candidate,
                                         role,split,out/"paired.jsonl"))
    return {role:totals(rs) for role,rs in groups.items()}


def sources():
    files=[HERE/n for n in ("edge_trials.py","edge_policy.py","random_cup_cell.py","random_orders.py",
           "adaptive_regrasp.py","cell.py","vision.py","regrasp_policy.py","regrasp_cell.py",
           "models/camera_model.json","models/retry_model.json")]
    files += [PROJECT/"projects"/d/n for d,n in (("franka_air_hockey","panda_ik.py"),
              ("franka_cup_cell","cup_scene.py"),("franka_cup_orders","order_scene.py"),("franka_cup_cell","policy.json"))]
    return {f.name:digest(f) for f in files}


def run(cell,camera,retry,out,mode,seed,base):
    recorded = read(SDK/"training_lab/runs/cup_handling/random_orders/exam_975000000000/plan.json")
    original=next(c for c in recorded["orders"] if c["seed"]==ORIGINAL)
    if mode=="pilot":
        arms={"original":base,"view_only":model(base,True,base["threshold_mm"]),
              "threshold_only":model(base,False,3.),"combined":model(base,True,3.)}
        save(out/"plan.json",dict(source=sources(),models=arms,case=original))
        cell.measure_cameras=True
        for role,p in arms.items():
            measure(cell,original,camera,retry,p,role,"pilot",out/"rows.jsonl")
        return
    candidates={f"clear_{int(t)}mm":model(base,True,t) for t in (3.,6.,9.)}
    train=edge_orders(seed)
    validation=orders(seed+3000,[3,1,5,2,4,4,2,5,1,3])
    test=orders(seed+6000,[2,4,1,5,3,3,1,5,4,2,4,5,2,3,1])
    ids=[c["seed"] for c in train+validation+test]
    if len(set(ids))!=len(ids) or ORIGINAL in ids:
        raise ValueError("Overlapping roles")
    known={c["seed"] for c in recorded["orders"]}
    old_root=SDK/"training_lab/runs/cup_handling/random_orders"
    for path in old_root.glob("round_*/protocol.json"):
        for split in read(path)["orders"].values():
            known.update(c["seed"] for c in split)
    for path in ROOT.glob("study_*/plan.json"):
        for split in ("train","validation","test"):
            known.update(c["seed"] for c in read(path)[split])
    if set(ids)&known:
        raise ValueError("Previously used layout seed")
    signature=sources()
    save(out/"plan.json",dict(start=utc(),sources=signature,baseline_sha=digest(BASE),configs=candidates,
         train=train,validation=validation,test=test,
         fit="rank training by complete orders, tipped orders, tipped cups, cups placed, elapsed physics time",
         promotion="original replay passes plus gain on both splits, no extra tip orders within any test size"))
    records={role:[] for role in candidates}
    roles=list(candidates)
    for i,c in enumerate(train):
        for role in roles[i%3:]+roles[:i%3]:
            records[role].append(measure(cell,c,camera,retry,candidates[role],role,"train",out/"training.jsonl"))
    scores={name:totals(rows) for name,rows in records.items()}
    def rank(name):
        s=scores[name]
        return (-s["pass_orders"],s["tip_orders"],s["tipped_cups"],-s["placed"],s["mean_physics_s"])
    choice=min(roles,key=rank)
    candidate=candidates[choice]
    save(out/"candidate.json",candidate)
    sha=digest(out/"candidate.json")
    save(out/"freeze.json",dict(utc=utc(),choice=choice,sha=sha,train=scores))
    cell.measure_cameras=True
    replay=measure(cell,original,camera,retry,candidate,"candidate","known_replay",out/"replay.jsonl")
    cell.measure_cameras=False
    val=evaluate(cell,camera,retry,base,candidate,validation,"validation",out)
    nominated=replay["passed"] and gain(val["candidate"],val["baseline"])
    save(out/"validation.json",dict(utc=utc(),candidate_sha=sha,groups=val,nominated=nominated))
    result=evaluate(cell,camera,retry,base,candidate,test,"test",out)
    rs=list(map(json.loads,(out/"paired.jsonl").read_text().splitlines()))
    by_count={str(n):{role:totals([r for r in rs if r["split"]=="test" and r["role"]==role and r["case"]["count"]==n])
                      for role in ("baseline","candidate")} for n in range(1,6)}
    for split,cases in (("validation",validation),("test",test)):
        for role in ("baseline","candidate"):
            assert [r["case"] for r in rs if r["role"]==role and r["split"]==split]==json.loads(json.dumps(cases))
    accepted=bool(nominated and gain(result["candidate"],result["baseline"]) and all(
        v["candidate"]["tip_orders"]<=v["baseline"]["tip_orders"] for v in by_count.values()))
    if sources()!=signature or digest(out/"candidate.json")!=sha:
        raise ValueError("Frozen experiment changed")
    hashes={n:digest(out/n) for n in ("plan.json","training.jsonl","candidate.json","freeze.json","replay.jsonl",
                                      "paired.jsonl","validation.json")}
    delta=Counter((b["passed"],a["passed"]) for b,a in zip(
        (r for r in rs if r["role"]=="baseline" and r["split"]=="test"),
        (r for r in rs if r["role"]=="candidate" and r["split"]=="test")))
    save(out/"complete.tmp",dict(utc=utc(),selected=choice,promoted=accepted,nominated=nominated,train=scores,
        replay_pass=replay["passed"],validation=val,test=result,test_by_count=by_count,
        test_rescued=delta[(False,True)],test_regressed=delta[(True,False)],sha=sha,hashes=hashes))
    (out/"complete.tmp").replace(out/"complete.json")
    print("END",choice,result,"promote",accepted,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("pilot","study"))
    parser.add_argument("--first-seed",type=int,default=DEFAULT_SEED)
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    out=ROOT/(f"study_{args.first_seed}" if args.mode=="study" else f"pilot_{args.first_seed}")
    with training_lock(ROOT):
        out.mkdir()
        from isaacsim import SimulationApp
        app=SimulationApp({"headless":True,"renderer":"RayTracedLighting","extra_args":[
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        code=1
        try:
            from edge_policy import EdgeCupCell
            cell=EdgeCupCell(app,True,read(PROJECT/"projects/franka_cup_cell/policy.json")["jaw_mm"])
            run(cell,read(HERE/"models/camera_model.json"),read(HERE/"models/retry_model.json")["threshold_n"],
                out,args.mode,args.first_seed,read(BASE))
            code=0
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            app.close(exit_code=code)

if __name__=="__main__":
    main()
