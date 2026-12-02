"""Review a completed density experiment using its camera observations, action traces and end-of-table records."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from clutter_stock import STOCK
from clutter_vision import fit, infer
from run_sorting import evidence


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(condition,message):
    if not condition:
        raise ValueError(message)


def review(run):
    p=read(run/"protocol.json")
    summary=read(run/"summary.json")
    model=read(run/"model.json")
    digest=hashlib.sha256((run/"model.json").read_bytes()).hexdigest()
    check(digest==summary["model_sha"]==read(run/"freeze.json")["sha256"],"Frozen model mismatch")
    groups=[set(p["train_seeds"]),set(p["vision_validation"]),
            {seed for _,seed in p["order_calibration"]},{seed for _,seed in p["test"]}]
    for i,seeds in enumerate(groups):
        check(all(seeds.isdisjoint(other) for other in groups[i+1:]),"Split leakage")
    observations=read(run/"camera_samples.json")
    check(all(r["layout"] in groups[0] for r in observations["train"]),"Unexpected training seed")
    check(all(r["layout"] in groups[1] for r in observations["validation"]),"Unexpected validation seed")
    counts={}
    for k in (3,1,5):
        classifier=fit(observations["train"],k)
        counts[k]=sum(infer(r,classifier)[0]==STOCK[r["name"]][0] for r in observations["validation"])
    chosen=max(counts,key=counts.get)
    check(model["vision"]==fit(observations["train"],chosen),"Visual selection mismatch")
    scenes=[json.loads(line) for line in (run/"scenes.jsonl").read_text().splitlines()]
    expected={(role,n,s) for n,s in p["order_calibration"] for role in p["ranking"]}
    expected.update(("test",n,s) for n,s in p["test"])
    actual=[(r["split"],r["count"],r["seed"]) for r in scenes]
    check(len(actual)==len(expected) and set(actual)==expected,"Missing or duplicate table")
    choices={policy:[sum(r["strict"] for r in scenes if r["split"]==policy),
                     sum(r["neighbour_events"] for r in scenes if r["split"]==policy)] for policy in p["ranking"]}
    check(choices==summary["calibration"] and max(choices,key=lambda k:(choices[k][0],-choices[k][1]))==model["order"],
          "Order selection mismatch")
    heldout={}
    families={}
    total_attempts=0
    for scene in scenes:
        stage,n,s=scene["split"],scene["count"],scene["seed"]
        room=run/f"{stage}_{n}_{s}"
        check(read(room/"scene.json")==scene,"Scene record mismatch")
        items=scene["items"]
        log=[json.loads(x) for x in (room/"attempts.jsonl").read_text().splitlines()] if scene["attempts"] else []
        check(len(log)==scene["attempts"]==len(list(room.glob("trace_*.npz"))),"Missing attempt")
        eligible=set()
        events=0
        missed=0
        doubles=0
        for i,row in enumerate(log):
            check(row["step"]==i,"Sequence gap")
            with np.load(room/f"trace_{i:02}.npz",allow_pickle=False) as f:
                names=f["names"].tolist()
                tr=f["frames"]
            check(set(names)==set(items) and len(names)==n and tr.shape[1:]==(n,9),"Body roster mismatch")
            check(np.isfinite(tr).all() and np.all(np.diff(tr[:,:,0],axis=0)==1),"Invalid physics trace")
            opened=row["opening"]
            hit=((tr[:opened,:,7:9].min(axis=2)>.025)&(tr[:opened,:,3]>.21)).sum(axis=0)>=6
            lifted={name for name,yes in zip(names,hit) if yes}
            check(lifted==set(row["lifted"]),"Bilateral contact mismatch")
            missed+=int(not lifted)
            doubles+=int(len(lifted)>1)
            for j,name in enumerate(names):
                if name in lifted:
                    ev=evidence(name,row["bin"],tr[:,j,:],row["start"],opened,size_mm=STOCK[name][1:])
                    check(all(bool(ev[key])==bool(row["evidence"][name][key]) for key in ("dynamic","settled","lifted")),
                          "Stored/refetched success differs")
                    if ev["dynamic"] and ev["settled"] and STOCK[name][0]==row["bin"] and len(lifted)==1:
                        eligible.add(name)
            neighbours={name for j,name in enumerate(names)
                        if name not in lifted and name!=row["matched"] and tr[0,j,2]<=.05
                        and np.linalg.norm(tr[:,j,1:3]-tr[0,j,1:3],axis=1).max()>.010}
            check(neighbours==set(row["neighbours_over_10mm"]),"Neighbour movement mismatch")
            events+=len(neighbours)
        total_attempts+=len(log)
        for name,state in items.items():
            check(state["strict"]==(name in eligible and state["location"]=="correct"),"End-of-table score mismatch")
        correct=sum(v["location"]=="correct" for v in items.values())
        wrong=sum(v["location"]=="wrong" for v in items.values())
        strict=sum(v["strict"] for v in items.values())
        check((strict,correct,wrong,events)==(scene["strict"],scene["correct"],scene["wrong"],scene["neighbour_events"]),"Table totals differ")
        if stage!="test":
            continue
        totals=heldout.setdefault(n,Counter())
        totals.update(dict(tables=1,objects=n,correct=correct,strict=strict,wrong=wrong,
                           outside_or_unsettled=n-correct-wrong,all_correct=int(correct==n),
                           all_strict=int(strict==n),neighbour_events=events,
                           initially_seen=scene["initial_seen"],ever_seen=scene["ever_seen"],elevated=scene["elevated_after_settle"],
                           no_lift=missed,multi_lift=doubles,attempts=len(log),physics_s=scene["physics_s"],wall_s=scene["wall_s"]))
        for name,v in items.items():
            c=families.setdefault(name.rsplit("_",1)[0],Counter())
            c.update(dict(objects=1,correct=int(v["location"]=="correct"),wrong=int(v["location"]=="wrong"),strict=int(v["strict"])))
    return dict(model_sha256=digest,all_table_attempts=total_attempts,counts=heldout,by_profile=families,
                selection=choices,vision_validation=counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    directory=parser.parse_args().run
    result=review(directory)
    print(json.dumps(result,indent=2))
