"""Recompute dosing and paired results from completed two-cup frame traces."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order(rows):
    if all(r["passed"] for r in rows):
        return (0, mean(r["action_s"] for r in rows), 0.)
    return (1, mean(abs(x) for r in rows for x in r["errors_ml"]),
            sum(r["peak_spill"] for r in rows))


def review(out):
    root = Path(__file__).resolve().parents[2]
    p = read(out/"protocol.json")
    summary, frozen = read(out/"summary.json"), read(out/"frozen_policy.json")
    require(summary["complete"] and all(digest(root/path)==h for path,h in p["source_sha"].items()),
            "Incomplete run or source drift")
    episodes = [json.loads(line) for line in (out/"episodes.jsonl").read_text().splitlines()]
    expected = {("train"+str(i), s) for i in range(p["training_rounds"]) for s in p["train_seeds"]}
    expected |= {(stage+"_"+role,s) for stage in ("val","test")
                 for role in ("baseline","candidate") for s in p[stage+"_seeds"]}
    require(len(episodes)==summary["episodes"]==len(expected)==18 and
            {(r["role"],r["seed"]) for r in episodes}==expected,"Case roster mismatch")
    initial = {}
    for r in episodes:
        path = out/(r["id"]+".jsonl.gz")
        require(digest(path)==r["trace_sha"],"Trace digest: "+str(path))
        signature = (r["initial_sha"],r["viscosity"])
        require(initial.setdefault(r["seed"], signature)==signature,"Paired initial conditions changed")
        at = round(r["action_s"]*60)
        require(math.isclose(at/60, r["action_s"]) and at<=1440,"Bad action time")
        peak, late, terminal, last_home = 0,0,None,0
        with gzip.open(path, "rt", encoding="utf8") as stream:
            for step, line in enumerate(stream,1):
                frame, phase, c, q, pose, sub = json.loads(line)
                require(frame==step and len(c)==5 and all(type(n) is int and n>=0 for n in c)
                        and sum(c)==2880 and sub>=4 and len(q)==7 and len(pose)==7
                        and all(math.isfinite(x) for x in q+pose), "Bad frame "+str(frame))
                peak = max(peak,c[4])
                if frame<=at:
                    last_home = last_home+1 if phase=="home" and c[3]==0 else 0
                if frame==at:
                    terminal = c
                if frame>at:
                    late=max(late,abs(c[0]-terminal[0]),abs(c[1]-terminal[1]))
        require(step==at+r["post_frames"], "Trace length differs from action and observation")
        require((last_home>=12)==r["full_home"], "Home duration mismatch")
        require(terminal==[r["end_partition"][k] for k in ("A","B","tube","air","spill")]
                and late==r["max_late_particles"] and peak==r["peak_spill"],"Terminal mismatch")
        dose=[n*p["particle_ml"] for n in terminal[:2]]
        error=[x-y for x,y in zip(dose,p["targets_ml"])]
        require(dose==r["doses_ml"] and error==r["errors_ml"] and
                r["passed"]==(r["valid"] and r["full_home"] and r["post_frames"]==120 and
                              max(map(abs,error))<=.5 and peak<=1 and late==0),"Assessment mismatch")
    require(len(set(x[0] for x in initial.values()))==len(initial),"Reused seed state")
    group=lambda role:[r for r in episodes if r["role"]==role]
    training=[group("train"+str(i)) for i in range(4)]
    policy=p["baseline"]
    for rows in training:
        require(all(r["reserves"]==policy for r in rows),"Training update mismatch")
        policy=[min(16.,max(0.,a+.85*mean(r["errors_ml"][i] for r in rows)))
                for i,a in enumerate(policy)]
    candidate=min(training,key=order)[0]["reserves"]
    require(candidate==frozen["candidate"] and
            frozen["recommended"]==min(("baseline","candidate"),key=lambda s:order(group("val_"+s))),
            "Selection mismatch")
    freeze_ns=(out/"frozen_policy.json").stat().st_mtime_ns
    require(all((out/(r["id"]+".jsonl.gz")).stat().st_ctime_ns >= freeze_ns
                for r in episodes if r["role"].startswith("test_")), "Test trace predates freeze")
    result={}
    for role in ("baseline","candidate"):
        params=p["baseline"] if role=="baseline" else candidate
        require(all(r["reserves"]==params for r in group("val_"+role)+group("test_"+role)),
                "Parameter mismatch")
        rows=group("test_"+role)
        result[role]=dict(reserves=params, joint_pass=sum(r["passed"] for r in rows),
                          mean_abs_ml=[mean(abs(r["errors_ml"][i]) for r in rows) for i in range(2)],
                          worst_abs_ml=[max(abs(r["errors_ml"][i]) for r in rows) for i in range(2)],
                          mean_action_s=mean(r["action_s"] for r in rows),
                          max_action_s=max(r["action_s"] for r in rows),
                          mean_wall_s=mean(r["wall_s"] for r in rows),
                          max_spill=max(r["peak_spill"] for r in rows),
                          cases=[{k:r[k] for k in ("seed","doses_ml","errors_ml","peak_spill","action_s","wall_s","passed")} for r in rows])
    result.update(episodes_reviewed=len(episodes), recommended=frozen["recommended"], trace_review=True)
    (out/"paired_results.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    print(json.dumps(review(ap.parse_args().run),indent=2))
