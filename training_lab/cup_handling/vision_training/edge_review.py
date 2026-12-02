"""Independently replay selection and verify paired results against saved Isaac Sim records."""
from collections import Counter
from datetime import datetime
import gzip
import json
import math
from pathlib import Path
import sys
import hashlib


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def key(row):
    successes = sum(c["carry_ok"] and c["stable"] and c["final_ok"] for c in row["cups"].values())
    assert successes==row["placed"]
    assert row["passed"]==(successes==row["case"]["count"] and not row["knocked"])
    assert not row["training_samples"]
    assert all(math.isfinite(row[x]) and row[x]>0 for x in ("physics_s","wall_s"))
    return row["passed"],bool(row["knocked"]),len(row["knocked"]),successes


def recount(rows):
    v=[key(r) for r in rows]
    return dict(orders=len(v),pass_orders=sum(x[0] for x in v),tip_orders=sum(x[1] for x in v),
                tipped_cups=sum(x[2] for x in v),placed=sum(x[3] for x in v),
                requested=sum(r["case"]["count"] for r in rows),
                mean_physics_s=round(sum(r["physics_s"] for r in rows)/len(v),3),
                mean_wall_s=round(sum(r["wall_s"] for r in rows)/len(v),3))


def match(a,b):
    if set(a)!=set(b) or any(abs(a[k]-b[k])>(.0011 if k.startswith("mean_") else 0) for k in a):
        raise ValueError(f"Different aggregate {a} versus {b}")


def improved(group):
    c,b=group["candidate"],group["baseline"]
    return (c["placed"]>=b["placed"] and c["pass_orders"]>=b["pass_orders"] and
            c["tip_orders"]<=b["tip_orders"] and c["tipped_cups"]<=b["tipped_cups"] and
            (c["pass_orders"]>b["pass_orders"] or c["tip_orders"]<b["tip_orders"]))


def review(directory):
    plan=read(directory/"plan.json")
    course=Path(__file__).resolve().parent
    project=course.parents[2]
    for name,value in plan["sources"].items():
        candidates=[course/name,course/"models"/name]
        candidates += [project/"projects"/parent/name for parent in ("franka_air_hockey","franka_cup_cell","franka_cup_orders")]
        matches=[f for f in candidates if f.is_file() and sha(f)==value]
        assert len(matches)==1, name
    assert sha(course/"models/regrasp_candidate_20261202.json")==plan["baseline_sha"]
    freeze=read(directory/"freeze.json")
    val=read(directory/"validation.json")
    result=read(directory/"complete.json")
    for name,value in result["hashes"].items():
        assert sha(directory/name)==value
    stamps=[datetime.fromisoformat(x) for x in (plan["start"],freeze["utc"],val["utc"],result["utc"])]
    assert all(x.tzinfo is not None for x in stamps) and stamps == sorted(stamps)
    assert sha(directory/"candidate.json")==freeze["sha"]==val["candidate_sha"]==result["sha"]
    train=lines(directory/"training.jsonl")
    choices={}
    for role in plan["configs"]:
        group=[r for r in train if r["role"]==role]
        assert [r["case"] for r in group]==plan["train"] and all(r["split"]=="train" for r in group)
        choices[role]=recount(group)
        match(choices[role],freeze["train"][role])
    assert len(train)==21
    choice=min(choices,key=lambda k:(-choices[k]["pass_orders"],choices[k]["tip_orders"],
        choices[k]["tipped_cups"],-choices[k]["placed"],choices[k]["mean_physics_s"]))
    assert result["selected"]==choice==freeze["choice"]
    assert plan["configs"][choice]==read(directory/"candidate.json")
    seeds=[r["seed"] for s in ("train","validation","test") for r in plan[s]]
    assert len(set(seeds))==len(seeds)==32
    probe=lines(directory/"replay.jsonl")
    assert len(probe)==1 and probe[0]["case"]["seed"] not in seeds
    paired=lines(directory/"paired.jsonl")
    assert len(paired)==50
    for split,num in (("validation",10),("test",15)):
        cases=plan[split]
        assert Counter(o["count"] for o in cases)=={i:num//5 for i in range(1,6)}
        for role in ("baseline","candidate"):
            rs=[r for r in paired if r["split"]==split and r["role"]==role]
            assert [r["case"] for r in rs]==cases
            match(recount(rs),result[split][role])
            if split=="test":
                for n in range(1,6):
                    match(recount([r for r in rs if r["case"]["count"]==n]),result["test_by_count"][str(n)][role])
    test=[r for r in paired if r["split"]=="test"]
    groups={r["role"]:{x["seed"]:x for x in test if x["role"]==r["role"]} for r in test}
    b,c=groups["baseline"],groups["candidate"]
    lost=sum(b[i]["passed"] and not c[i]["passed"] for i in b)
    saved=sum(c[i]["passed"] and not b[i]["passed"] for i in c)
    assert (lost,saved)==(result["test_regressed"],result["test_rescued"])
    g=result["test_by_count"]
    passed=bool(probe[0]["passed"] and improved(result["validation"]) and improved(result["test"]) and
                all(x["candidate"]["tip_orders"]<=x["baseline"]["tip_orders"] for x in g.values()))
    assert result["promoted"]==passed
    assert bool(probe[0]["passed"] and improved(result["validation"]))==val["nominated"]
    diag=directory.parent/"diagnosis_001"
    diagnosis=read(diag/"diagnosis.json")
    assert diagnosis["trace_sha"]==sha(diag/"trace.jsonl.gz")
    with gzip.open(diag/"trace.jsonl.gz","rt",encoding="utf8") as f:
        trace=[json.loads(line) for line in f]
    assert [r["frame"] for r in trace]==list(range(1,1+len(trace)))
    assert abs(len(trace)/120-diagnosis["result"]["physics_s"])<1.e-7
    first=next(r for r in trace if r["tilt"]>30)
    assert first==diagnosis["first_tilt"] and first["op"]=="first_B"
    orig=diagnosis["original"]
    assert orig["case"]==diagnosis["result"]["case"]==probe[0]["case"]
    assert orig["knocked"]==diagnosis["result"]["knocked"]==["B"]
    assert orig["placed"]==diagnosis["result"]["placed"]==2
    pilot_dir=directory.parent/"pilot_982430000000"
    pilot=lines(pilot_dir/"rows.jsonl")
    assert len(pilot)==4 and all(r["case"]==orig["case"] for r in pilot)
    pilot_arms={r["role"]:dict(passed=r["passed"],placed=r["placed"],tips=len(r["knocked"]),
                    first_camera_error_mm=round(r["scans"][0]["B"]["error_mm"],3),
                    first_bilateral_probe_n=round(r["cups"]["B"]["attempts"][0]["probe_n"],3)) for r in pilot}
    return dict(protocol="edge_recovery_rgb_grasp_v1",selected=choice,promoted=passed,model_sha=freeze["sha"],
        baseline_sha=plan["baseline_sha"],counts=dict(calibration=21,replay=1,validation=20,test=30),
        diagnosis=dict(first_tilt_time_s=round(first["frame"]/120,4),first_tilt_deg=round(first["tilt"],3),
                       phase=first["motion"],finger_force_n=first["contact"],
                       peak_descent_deg=round(max(r["tilt"] for r in trace if r["op"]=="first_B" and r["motion"]=="descend"),3),
                       original_placed=orig["placed"],reproduced_placed=diagnosis["result"]["placed"]),
        pilot=pilot_arms,training=choices,replay_pass=probe[0]["passed"],validation=result["validation"],test=result["test"],
        test_by_count=g,test_rescued=saved,test_regressed=lost,paired_sha=sha(directory/"paired.jsonl"))


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary=review(d)
    f=d/"reviewed.json"
    if f.exists():
        assert read(f)==summary
    else:
        with f.open("x",encoding="utf8") as out:
            json.dump(summary,out,indent=2,allow_nan=False)
            out.write("\n")
    print("AUDITED",summary["selected"],summary["promoted"],summary["test"])
