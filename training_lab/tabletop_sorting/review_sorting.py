"""Rebuild the frozen policy and recompute individual toss gates from PhysX traces."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from run_sorting import CATALOG,evidence,fit,sha,summarize


def check(value,message):
    if not value:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_text("utf8"))


def review(d):
    plan=read(d/"protocol.json")
    report=read(d/"summary.json")
    freeze=read(d/"freeze.json")
    model=read(d/"model.json")
    raw=[json.loads(s) for s in (d/"scenes.jsonl").read_text("utf8").splitlines()]
    groups={}
    for row in raw: groups.setdefault(row["split"],[]).append(row)
    seeds=plan["vision_train"]+plan["vision_validation"]+[plan["physical_calibration"],plan["validation"],plan["latency_pair_seed"]]+plan["test_seeds"]
    check(len(set(seeds))==len(seeds),"split overlap")
    check(freeze["model_sha"]==report["model_sha"]==sha(d/"model.json"),"weight digest")
    for n,digest in plan["sources"].items():
        check(sha(Path(__file__).resolve().parent/n)==digest,"source changed: "+n)
    samples=read(d/"rgb_training.json")
    check({x["seed"] for x in samples}==set(plan["vision_train"]),"training split")
    check(all(x["bin"]==CATALOG[x["name"]][0] for x in samples),"class labels")
    rebuilt=fit(samples)
    check(rebuilt["prototypes"]==model["vision"]["prototypes"] and np.allclose(rebuilt["scale"],model["vision"]["scale"])
          and np.allclose(rebuilt["affine"],model["vision"]["affine"]),"vision refit")
    schedule={**{f"cal{i}":[plan["physical_calibration"]] for i in range(len(plan["offsets"]))},
              "validation":[plan["validation"]],"test":plan["test_seeds"],
              "delayed":[plan["latency_pair_seed"]],"compensated":[plan["latency_pair_seed"]]}
    check(set(groups)==set(schedule),"unexpected stage")
    example_flight=[]
    for stage,seeds_for_stage in schedule.items():
        group=groups[stage]
        check([(r["scene_seed"],r["half"]) for r in group]==[(seed,h) for seed in seeds_for_stage for h in (0,1)],"missing scenes")
        for row in group:
            check(len(row["items"])==6 and len({r["name"] for r in row["items"]})==6,"stock mix")
            for r in row["items"]:
                if not r["detected"]:
                    check(not r["passed"],"missing detection marked passed")
                    continue
                n=r["name"]; k=r["aim"]
                basename=f'{stage}_{row["scene_seed"]}_{row["half"]}_{r["slot"]}.npz'
                with np.load(d/basename,allow_pickle=False) as trace:
                    t=trace["frames"]; start=int(trace["start"]); opened=int(trace["open_applied"])
                    check(opened-int(trace["open_command"])==(plan["latency_ticks"] if stage in ("delayed","compensated") else 0),"actuation lag")
                    check(np.isfinite(t).all() and np.all(np.diff(t[:,0])==1),"physics rows")
                    ev=evidence(n,k,t,start,opened)
                for flag in ("dynamic","lifted","settled","release_outside_front_rim","air_frames","free_forward_mm"):
                    check(ev[flag]==r[flag],"trace mismatch "+flag)
                check(r["classified"]==(CATALOG[n][0]==k),"classification mismatch")
                check(r["passed"]==bool(r["classified"] and ev["dynamic"] and ev["settled"] and r["final_correct_bin"]),"pass mismatch")
                if r["passed"] and stage=="test": example_flight.append(r["free_forward_mm"])
            check(row["passed"]==all(r["passed"] for r in row["items"]),"scene mask")
        if stage in ("test","validation","compensated","delayed"):
            expected=report.get(stage,report["latency"].get(stage))
            check(summarize(group)==expected,"summary mismatch "+stage)
    counts=Counter(r["name"] for row in groups["test"] for r in row["items"])
    check(set(counts)==set(CATALOG) and set(counts.values())=={3},"test coverage")
    for k in ("round","box"):
        scores={}
        for i,y in enumerate(plan["offsets"]):
            cases=[r for row in groups[f"cal{i}"] for r in row["items"] if r["truth"]==k and r["passed"]]
            from sort_vision import BINS
            err=[np.linalg.norm(np.array(r["final_xyz"][:2])-BINS[k]) for r in cases]
            scores[y]=(-len(cases),round(float(np.mean(err)),5) if err else 10.,abs(y-.032))
        check(min(scores,key=scores.get)==model["release_y"][k],"release selection")
    return dict(source="UMI-inspired tabletop task in Isaac Sim",camera=report["camera"],catalog_counts=dict(counts),
                release_y_m=model["release_y"],validation=report["validation"],test=report["test"],
                latency_50ms=report["latency"],passed_per_type=report["by_type"],physical_toss_attempts=6*len(raw),
                screened_free_flight_mm=[min(example_flight),max(example_flight)] if example_flight else [],
                model_sha256=freeze["model_sha"],frozen_utc=freeze["utc"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    report=review(args.directory)
    if args.save:
        destination=args.directory/"reviewed.json"
        if destination.exists():
            check(read(destination)==report,"existing review differs")
        else:
            destination.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))
