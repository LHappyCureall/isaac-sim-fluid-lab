"""Audit completed local rounds and evaluate the frozen champion on fresh tables."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from collections import Counter
from adaptive_regrasp import digest, read, save, training_lock, utc
from train_random_cups import fit, qualifies, training_samples, compatible, LIFT_ONLY_RUNNER, orders, simulate, HERE
from random_orders import fixture


def lines(path):
    return [json.loads(x) for x in path.read_text("utf8").splitlines()]


def group(rows):
    def fields(row):
        placed = sum(c["carry_ok"] and c["stable"] and c["final_ok"] for c in row["cups"].values())
        assert placed == row["placed"]
        assert row["passed"] == (placed == row["case"]["count"] and not row["knocked"])
        assert math.isfinite(row["wall_s"]) and row["wall_s"] > 0 and row["physics_s"] > 0
        return placed, row["passed"], bool(row["knocked"])
    res = [fields(row) for row in rows]
    return dict(orders=len(rows),passed=sum(r[1] for r in res),tipped=sum(r[2] for r in res),
                placed=sum(r[0] for r in res),requested=sum(r["case"]["count"] for r in rows),
                mean_physics_s=round(sum(r["physics_s"] for r in rows)/len(rows),3),
                mean_wall_s=round(sum(r["wall_s"] for r in rows)/len(rows),3))


def compare_kinds(rows):
    out = {}
    for n in range(1,6):
        selected = [r for r in rows if r["case"]["count"]==n]
        if selected:
            out[str(n)] = group(selected)
    return out


def audit(root, paths, base, private_dirs):
    signature = {p.name:digest(p) for p in paths}
    samples = []
    seeds = set()
    history = []
    champ, model_file = "three_cup_champion",base
    for d in private_dirs:
        k = int(d.name[6:])
        record, protocol = read(d/"complete.json"), read(d/"protocol.json")
        assert record["signature"] == protocol["signature"] and compatible(record["signature"],signature)
        assert record["parent"] == protocol["parent"] == champ
        for name,sha in record["hashes"].items():
            assert digest(d/name)==sha
        frozen = read(d/"freeze.json")
        assert frozen["candidate_sha"]==digest(d/"candidate.json") and frozen["parent"]==champ
        assert protocol["started"] <= frozen["utc"] <= read(d/"validation_decision.json")["utc"] <= record["finished"]
        train,paired = lines(d/"train.jsonl"),lines(d/"paired.jsonl")
        segments = []
        for split in ("train","validation","test"):
            plan = protocol["orders"][split]
            expected = json.loads(json.dumps(orders(k,split)))
            assert plan == expected and not seeds.intersection(c["seed"] for c in plan)
            seeds.update(c["seed"] for c in plan)
            roles = ["collection"] if split=="train" else ["parent","candidate"]
            measures = {}
            for role in roles:
                rs = [r for r in train+paired if r["split"]==split and r["role"]==role]
                assert [r["case"] for r in rs] == plan
                if split!="train":
                    assert not any(r["training_samples"] for r in rs)
                measures[role] = group(rs)
                actual = record["groups"][split] if split=="train" else record["groups"][split][role]
                for key in ("orders","tipped","passed","placed","mean_physics_s","mean_wall_s"):
                    assert abs(measures[role][key]-actual[key]) <= .0011
            segments.append(measures)
        assert len(train)==10 and len(paired)==20
        added = [s for r in train for s in training_samples(r)]
        assert len(samples)==protocol["prior_samples"] and len(added)==record["new_samples"]
        samples += added
        assert record["cumulative_samples"]==len(samples)
        import numpy as np
        candidate = read(d/"candidate.json")
        refit = fit(samples,use_delivery=record["signature"]["train_random_cups.py"] != LIFT_ONLY_RUNNER)
        for key in ("matrix","position_matrix","threshold_mm","cap_mm","training_samples","failed_first_attempts"):
            assert np.allclose(refit[key],candidate[key],rtol=0,atol=1.e-9)
        assert candidate.get("risk_definition")==refit.get("risk_definition")
        assert candidate.get("additional_delivery_failures")==refit.get("additional_delivery_failures")
        nominated = qualifies(segments[1]["candidate"],segments[1]["parent"])
        promoted = nominated and qualifies(segments[2]["candidate"],segments[2]["parent"])
        assert nominated==read(d/"validation_decision.json")["qualified"] and promoted==record["promoted"]
        history.append(dict(run=d.name,parent=champ,new_samples=len(added),cumulative_samples=len(samples),
                            train=segments[0]["collection"],validation=segments[1],test=segments[2],promoted=promoted,threshold_mm=candidate["threshold_mm"],
                            risk_definition=candidate.get("risk_definition","lift_or_tip")))
        if promoted:
            champ,model_file = d.name,d/"candidate.json"
    return history,seeds,champ,model_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--last-round",type=int,required=True)
    p.add_argument("--first-seed",type=int,required=True)
    opts = p.parse_args()
    sdk = Path(os.environ["ISAAC_PATH"])
    project = HERE.parents[2] if (HERE.parents[2]/"projects/franka_cup_orders").exists() else sdk
    root = sdk/"training_lab/runs/cup_handling/random_orders"
    for name in ("franka_cup_cell","franka_cup_orders","franka_air_hockey"):
        sys.path.append(str(project/"projects"/name))
    base = HERE/"models/regrasp_candidate_20261202.json"
    camera = HERE/"models/camera_model.json"
    retry = HERE/"models/retry_model.json"
    jaw = project/"projects/franka_cup_cell/policy.json"
    paths = [HERE/n for n in ("train_random_cups.py","random_cup_cell.py","random_orders.py","adaptive_regrasp.py",
                              "cell.py","vision.py","regrasp_cell.py","regrasp_policy.py")]
    paths += [camera,retry,base,jaw,project/"projects/franka_cup_cell/cup_scene.py",
              project/"projects/franka_cup_orders/order_scene.py",project/"projects/franka_air_hockey/panda_ik.py"]
    with training_lock(root):
        dirs = [p.parent for p in sorted(root.glob("round_*/complete.json")) if int(p.parent.name[6:])<=opts.last_round]
        if not dirs or int(dirs[-1].name[6:])!=opts.last_round:
            raise ValueError("Final round incomplete")
        history,used,champ,model_file = audit(root,paths,base,dirs)
        roster = [fixture(opts.first_seed+i,1+(i*3)%5) for i in range(15)]
        used.update(c["seed"] for p in root.glob("exam_*/plan.json") for c in read(p)["orders"])
        if any(c["seed"] in used for c in roster):
            raise ValueError("Exam seed already used")
        out = root/f"exam_{opts.first_seed}"
        out.mkdir()
        sha = digest(model_file)
        save(out/"plan.json",dict(frozen=utc(),champion=champ,model_sha=sha,orders=roster))
        from isaacsim import SimulationApp
        app = SimulationApp({"headless":True,"renderer":"RayTracedLighting","extra_args":[
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        code = 1
        try:
            from random_cup_cell import RandomCupCell
            cell = RandomCupCell(app,True,read(jaw)["jaw_mm"])
            model = read(model_file)
            rows = [simulate(cell,c,read(camera),read(retry)["threshold_n"],model,"exam","champion",
                             out/"exam.jsonl") for c in roster]
            assert digest(model_file)==sha and not any(r["training_samples"] for r in rows)
            assert [r["case"] for r in lines(out/"exam.jsonl")]==read(out/"plan.json")["orders"]
            summary = dict(protocol="random_empty_cups_v1",finished=utc(),rounds=history,champion=champ,
                champion_sha=sha,exam=group(rows),exam_by_cup_count=compare_kinds(rows),
                layouts=dict(Counter(r["case"]["layout"] for r in rows)),
                failures=[dict(seed=r["seed"],count=r["case"]["count"],layout=r["case"]["layout"],
                               placed=r["placed"],knocked=r["knocked"],reason=r["reason"],
                               cup_failures={n:{k:c[k] for k in ("carry_ok","stable","final_ok")}
                                 for n,c in r["cups"].items() if not(c["carry_ok"] and c["stable"] and c["final_ok"])})
                          for r in rows if not r["passed"]],
                journal_sha=digest(out/"exam.jsonl"))
            save(out/"reviewed.json",summary)
            print("EXAM",summary["exam"],"champion",champ,flush=True)
            code = 0
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            app.close(exit_code=code)


if __name__=="__main__":
    main()
