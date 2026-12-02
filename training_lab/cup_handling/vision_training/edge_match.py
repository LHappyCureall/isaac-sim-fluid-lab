"""Confirm a frozen edge candidate against the actual champion of concurrent local training."""
from pathlib import Path
import sys
import json
from collections import Counter
import math
from edge_trials import (HERE, SDK, ROOT, PROJECT, BASE, sources, measure, totals, gain, fixture,
                          evaluate, digest, read, save, utc, training_lock)
from train_random_cups import lineage


def incumbent():
    runs=SDK/"training_lab/runs/cup_handling/random_orders"
    finished=sorted(runs.glob("round_*/complete.json"))
    if not finished:
        return read(BASE),"three_cup_champion",BASE
    signature=read(finished[-1])["signature"]
    parent,which=lineage(runs,signature,BASE)[1:]
    path=BASE if which=="three_cup_champion" else runs/which/"candidate.json"
    assert read(path)==parent
    return parent,which,path


def schedule(first,num):
    result=[]
    for i in range(num):
        count=1+(i*3)%5
        # Each block contains one of every size. Alternate unrestricted and edge layouts.
        for j in range(90):
            case=fixture(first+100*i+j,count)
            if (i//5)%2==0 or case["layout"]=="near_edge":
                result.append(case)
                break
        else: raise ValueError("Insufficient near-edge cases")
    return result


def main():
    study=ROOT/"study_982430000000"
    if not read(study/"reviewed.json")["promoted"]:
        raise RuntimeError("The frozen candidate did not pass the initial comparison")
    out=ROOT/"incumbent_match_001"
    with training_lock(ROOT):
        out.mkdir()
        parent,name,path=incumbent()
        candidate=read(study/"candidate.json")
        sha=digest(study/"candidate.json")
        base_sha=digest(path)
        v=schedule(984110000000,10)
        test=schedule(984110010000,20)
        orig=next(c for c in read(SDK/"training_lab/runs/cup_handling/random_orders/exam_975000000000/plan.json")["orders"]
                  if c["seed"]==975000000004)
        used={orig["seed"]}
        old=SDK/"training_lab/runs/cup_handling/random_orders"
        for p in list(old.glob("round_*/protocol.json"))+[study/"plan.json"]:
            plan=read(p)
            buckets=plan["orders"] if "orders" in plan else plan
            used.update(c["seed"] for s in ("train","validation","test") for c in buckets[s])
        for p in old.glob("exam_*/plan.json"):
            used.update(c["seed"] for c in read(p)["orders"])
        seeds=[c["seed"] for c in v+test]
        assert len(set(seeds))==30 and not set(seeds)&used
        save(out/"plan.json",dict(utc=utc(),baseline=name,baseline_sha=base_sha,candidate_sha=sha,
            source=sources(),runner_sha=digest(Path(__file__)),validation=v,test=test,
            rule="Both splits gain in order passes or tip orders, no loss in order passes, cups placed, tip orders, tipped cups; neither test stratum has more tip orders or fewer passed orders. Known replay must pass."))
        from isaacsim import SimulationApp
        app=SimulationApp({"headless":True,"renderer":"RayTracedLighting","extra_args":[
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        code=1
        try:
            from edge_policy import EdgeCupCell
            cell=EdgeCupCell(app,True,read(PROJECT/"projects/franka_cup_cell/policy.json")["jaw_mm"])
            camera=read(HERE/"models/camera_model.json")
            retry=read(HERE/"models/retry_model.json")["threshold_n"]
            replay={role:measure(cell,orig,camera,retry,policy,role,"replay",out/"replay.jsonl")["passed"]
                    for role,policy in (("baseline",parent),("candidate",candidate))}
            val=evaluate(cell,camera,retry,parent,candidate,v,"validation",out)
            nominated=bool(replay["candidate"] and gain(val["candidate"],val["baseline"]))
            save(out/"validation.json",dict(utc=utc(),groups=val,nominated=nominated))
            scores=evaluate(cell,camera,retry,parent,candidate,test,"test",out)
            rs=list(map(json.loads,(out/"paired.jsonl").read_text().splitlines()))
            by_size={}
            strata={}
            tests={}
            for role in ("baseline","candidate"):
                tests[role]=[r for r in rs if r["split"]=="test" and r["role"]==role]
                assert [r["case"] for r in tests[role]]==json.loads(json.dumps(test))
                by_size[role]={str(n):totals([r for r in tests[role] if r["case"]["count"]==n]) for n in range(1,6)}
                strata[role]={label:totals([r for i,r in enumerate(tests[role]) if (i//5)%2==b])
                              for b,label in enumerate(("unrestricted","edge"))}
            eligible=bool(nominated and gain(scores["candidate"],scores["baseline"]) and all(
                strata["candidate"][s]["pass_orders"]>=strata["baseline"][s]["pass_orders"] and
                strata["candidate"][s]["tip_orders"]<=strata["baseline"][s]["tip_orders"] for s in strata["baseline"]))
            assert digest(study/"candidate.json")==sha and digest(path)==base_sha
            pairs=Counter((b["passed"],c["passed"]) for b,c in zip(tests["baseline"],tests["candidate"]))
            save(out/"complete.tmp",dict(utc=utc(),baseline=name,baseline_sha=base_sha,candidate_sha=sha,replay=replay,
                 validation=val,test=scores,test_by_count=by_size,strata=strata,eligible=eligible,
                 test_rescued=pairs[(False,True)],test_regressed=pairs[(True,False)],
                 hashes={n:digest(out/n) for n in ("plan.json","replay.jsonl","validation.json","paired.jsonl")}))
            (out/"complete.tmp").replace(out/"complete.json")
            print("INCUMBENT",name,"eligible",eligible,"test",scores,flush=True)
            code=0
        except Exception:
            import traceback
            traceback.print_exc()
        finally: app.close(exit_code=code)

if __name__=="__main__":
    main()
