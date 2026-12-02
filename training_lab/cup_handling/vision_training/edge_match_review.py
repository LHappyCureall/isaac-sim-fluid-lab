"""Audit the new-layout match against the continuous trainer's recorded incumbent."""
import json
from datetime import datetime
from pathlib import Path
import sys
from edge_review import lines, read, sha, recount, match, improved


def audit(out):
    trial=out.parent/"study_982430000000"
    plan,result,val=(read(out/p) for p in ("plan.json","complete.json","validation.json"))
    assert plan["runner_sha"]==sha(Path(__file__).with_name("edge_match.py"))
    assert plan["source"]==read(trial/"plan.json")["sources"]
    assert plan["candidate_sha"]==result["candidate_sha"]==sha(trial/"candidate.json")
    assert result["baseline"]==plan["baseline"]
    old=out.parent.parent/"random_orders"
    if plan["baseline"]=="three_cup_champion":
        baseline=Path(__file__).parent/"models/regrasp_candidate_20261202.json"
    else:
        baseline=old/plan["baseline"]/"candidate.json"
        historic=read(baseline.parent/"complete.json")
        assert historic["promoted"] and historic["hashes"]["candidate.json"]==sha(baseline)
    assert sha(baseline)==plan["baseline_sha"]==result["baseline_sha"]
    stamps=[datetime.fromisoformat(r["utc"]) for r in (plan,val,result)]
    assert stamps==sorted(stamps)
    for n,h in result["hashes"].items(): assert sha(out/n)==h
    rows=lines(out/"paired.jsonl")
    assert len(rows)==60
    replay=lines(out/"replay.jsonl")
    assert len(replay)==2 and replay[0]["case"]==replay[1]["case"] and replay[0]["case"]["seed"]==975000000004
    assert {r["role"]:r["passed"] for r in replay}==result["replay"]
    tests={}
    used=set()
    for split,size in (("validation",10),("test",20)):
        roster=plan[split]
        assert len(roster)==size and len({c["seed"] for c in roster})==size
        assert not used.intersection(c["seed"] for c in roster)
        used.update(c["seed"] for c in roster)
        for role in ("baseline","candidate"):
            rs=[r for r in rows if r["role"]==role and r["split"]==split]
            assert [r["case"] for r in rs]==roster
            match(recount(rs),result[split][role])
            if split=="test":
                tests[role]=rs
                for n in range(1,6):
                    subset=[r for r in rs if r["case"]["count"]==n]
                    assert len(subset)==4
                    match(recount(subset),result["test_by_count"][role][str(n)])
                for j,label in enumerate(("unrestricted","edge")):
                    subset=[r for i,r in enumerate(rs) if i//5%2==j]
                    assert len(subset)==10 and (not j or all(r["case"]["layout"]=="near_edge" for r in subset))
                    match(recount(subset),result["strata"][role][label])
    sources=list(old.glob("round_*/protocol.json"))+[trial/"plan.json"]
    histories=[read(p) for p in sources]
    past={c["seed"] for h in histories for s in ("train","validation","test") for c in h.get("orders",h)[s]}
    past.update(c["seed"] for p in old.glob("exam_*/plan.json") for c in read(p)["orders"])
    assert not used.intersection(past)
    diffs=[(b["passed"],c["passed"]) for b,c in zip(tests["baseline"],tests["candidate"])]
    assert diffs.count((False,True))==result["test_rescued"] and diffs.count((True,False))==result["test_regressed"]
    s=result["strata"]
    nominate=result["replay"]["candidate"] and improved(result["validation"])
    assert val["nominated"]==nominate
    eligible=nominate and improved(result["test"]) and all(
        s["candidate"][k]["pass_orders"]>=s["baseline"][k]["pass_orders"] and
        s["candidate"][k]["tip_orders"]<=s["baseline"][k]["tip_orders"] for k in ("unrestricted","edge"))
    assert eligible==result["eligible"]
    return {k:result[k] for k in ("baseline","baseline_sha","candidate_sha","replay","validation","test",
                                  "test_by_count","strata","eligible","test_regressed","test_rescued")}


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary=audit(d)
    f=d/"reviewed.json"
    if f.exists(): assert read(f)==summary
    else:
        with f.open("x", encoding="utf8") as file:
            json.dump(summary,file,indent=2,allow_nan=False)
            file.write("\n")
    print("MATCH AUDITED",summary["baseline"],summary["eligible"],summary["test"])
