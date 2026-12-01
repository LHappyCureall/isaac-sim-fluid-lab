"""Check fresh order runs against the plan, recompute gates from raw sampled physics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime

GOALS=dict(zip("ABC",(5.,10.,15.)))
SLOTS=dict(zip("ABC",((.365,.155),(.465,.155),(.565,.155))))
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def review(folder,model,plan):
    result=read(folder/"result.json")
    start=read(folder/"start.json")
    assert result["kind"]=="three_cup_order"
    assert all(result[k]==plan[k] for k in ("seed","layout","sequence"))
    assert datetime.fromisoformat(start["utc"])>datetime.fromisoformat(read(model)["frozen_utc"])
    assert result["model_sha256"]==start["model_sha256"]==hashlib.sha256(model.read_bytes()).hexdigest()
    assert result["seed"] not in read(model)["training_seeds"]
    frozen=read(model)["simulation_source_sha256"]
    assert start["source_sha256"].keys()==frozen.keys()
    for name,digest in start["source_sha256"].items():
        if digest!=frozen[name]:
            # The public bundle strips a single terminal blank line from the two runtime files.
            data=Path(__file__).with_name(name).read_bytes()
            assert hashlib.sha256(data).hexdigest()==digest and hashlib.sha256(data+b"\n").hexdigest()==frozen[name]
    assert result["total_particles"]==1350 and math.isclose(result["source_mass_kg"],.036,abs_tol=1e-8)
    phases=[json.loads(s) for s in (folder/"trace.jsonl").read_text().splitlines()]
    rows=[r for ph in phases for r in ph["rows"]]
    steps=[0]+[r["frame"] for r in rows]
    assert all(0<b-a<=6 for a,b in zip(steps,steps[1:]))
    assert math.isclose(steps[-1]/120,result["physics_s"],abs_tol=.00051)
    for r in rows:
        total=r["stock"]
        for s in r["cups"].values():
            assert all(math.isfinite(v) for v in [*s["p"],*s["force"],s["tilt"],s["speed"]])
            assert 0<=s["count"]<=1350
            total+=s["count"]
        assert total<=1350 and 0<=r["spill"]<=1350
    end=rows[-1]
    outside=1350-end["stock"]-sum(s["count"] for s in end["cups"].values())
    spill=max(r["spill"] for r in rows)
    assert result["outside_particles"]==outside and result["peak_sampled_table_spill_particles"]==spill
    first_spill=next(({"phase":ph["phase"],"physics_s":round(r["frame"]/120,3),"already_on_table":r["spill"]}
                      for ph in phases for r in ph["rows"] if r["spill"]>1),None)
    ml={n:end["cups"][n]["count"]*result["particle_ml"] for n in "ABC"}
    assert ml==result["final_ml"]
    byphase=lambda name:[ph["rows"] for ph in phases if ph["phase"]==name]
    checks={}
    for i,n in enumerate(result["sequence"]):
        gates={}
        for ph,k in [("carry_empty","empty_carry"),("carry_full","full_carry")]:
            blocks=byphase(ph)
            if len(blocks)<=i:
                gates[k]=False
                continue
            cs=[r["cups"][n] for r in blocks[i]]
            gates[k]=min(s["p"][2] for s in cs)>=.15 and sum(min(s["force"])>.02 for s in cs)/len(cs)>=.8
        stations=byphase("park_arm")
        if len(stations)>i:
            s=stations[i][-1]["cups"][n]
            gates["station"]=math.dist(s["p"][:2],[.515,0])<.008 and s["count"]==0 and max(s["force"])<.02 and s["speed"]<.02 and s["tilt"]<6 and abs(s["p"][2]-.10)<.004
        else:
            gates["station"]=False
        settled=byphase("settle_tray")
        gates["stable"]=len(settled)>i and all(r["cups"][n]["speed"]<.015 and max(r["cups"][n]["force"])<.02 for r in settled[i])
        s=end["cups"][n]
        gates["correct_slot"]=math.dist(s["p"][:2],SLOTS[n])<=.008 and abs(s["p"][2]-.104)<.004 and s["tilt"]<=5 and s["speed"]<.015
        gates["correct_dose"]=abs(ml[n]-GOALS[n])<=.5
        for k,v in result["gates"].get(n,{}).items():
            assert gates[k]==v,(n,k)
        checks[n]=gates
    ok=all(all(g.values()) for g in checks.values()) and result["camera_layout"]==plan["layout"] and outside<=1 and result["peak_sampled_table_spill_particles"]<=1
    assert ok==result["passed"]
    return dict(**plan,camera_layout=result["camera_layout"],final_ml=ml,errors_ml={n:v-GOALS[n] for n,v in ml.items()},
                gates=checks,passed=ok,physics_s=result["physics_s"],wall_s=result["wall_s_including_startup"],
                peak_sampled_spill=result["peak_sampled_table_spill_particles"],outside_final=outside,
                remaining_ml=end["stock"]*result["particle_ml"],dose_details=result["doses"],spill_limit_first_observed=first_spill)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("--policy",type=Path,default=Path(__file__).with_name("order_policy.json"))
    p.add_argument("--study",type=Path,default=Path(__file__).with_name("study.json"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    plan=read(a.study)
    tests=[review(a.runs/c["id"],a.policy,c) for c in plan["test"]]
    assert len({t["seed"] for t in tests})==len(tests)
    report=dict(kind=plan["kind"],policy_sha256=hashlib.sha256(a.policy.read_bytes()).hexdigest(),
                pass_count=sum(t["passed"] for t in tests),order_count=len(tests),tests=tests)
    with a.out.open("x",encoding="utf8") as f:
        f.write(json.dumps(report,indent=2)+"\n")
    print(report["pass_count"],"/",len(tests))
