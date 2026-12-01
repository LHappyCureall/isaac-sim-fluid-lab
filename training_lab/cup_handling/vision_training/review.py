"""Check the recorded orders against the study plan and export aggregate results."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected(stage, plan):
    if stage == "localization":
        return [("test", mode, seed) for seed in plan["test"] for mode in ("fixed", "visual")]
    if stage == "recovery":
        return ([("development", "visual", seed) for seed in plan["development"]]
                + [("test", mode, seed) for seed in plan["test"] for mode in ("visual", "retry")])
    return ([("development", "indexed", seed) for seed in plan["indexed_development"]]
            + [("test", "indexed", seed) for seed in plan["indexed_test"]]
            + [("development", "moving", seed) for _ in plan["lead_candidates"] for seed in plan["moving_development"]]
            + [("test", "moving", seed) for seed in plan["moving_test"]])


def metrics(rows):
    cups = [cup for r in rows for cup in r["cups"].values()]
    carried = [cup for cup in cups if cup["carry_ok"]]
    full = [cup for cup in carried if cup["stable"] and cup["final_ok"]]
    rescues = [cup for cup in full if len(cup["attempts"]) == 2 and not cup["first_probe_lift_ok"]]
    errors = [err for r in rows for err in r.get("errors_mm", {}).values()]
    knock_unknown = [r for r in rows if "knocked" not in r]
    actions = [r["physics_s"] for r in rows if "physics_s" in r]
    return dict(orders=len(rows), passed=sum(r["passed"] for r in rows),
                knockover_orders=sum(bool(r.get("knocked")) for r in rows),
                knockover_unobserved=len(knock_unknown), cups_attempted=len(cups), cups_placed=len(full),
                first_probe_misses=sum(not cup["first_probe_lift_ok"] for cup in cups),
                retries=sum(len(cup["attempts"]) == 2 for cup in cups), rescued=len(rescues),
                mean_observation_error_mm=round(mean(errors),3) if errors else None,
                worst_placed_error_mm=round(max(c["slot_error_mm"] for c in full),3) if full else None,
                mean_action_s=round(mean(actions),3) if actions else None,
                timed_actions=len(actions), mean_wall_s=round(mean(r["wall_s"] for r in rows),3))


def review(root):
    result = dict(kind="franka_empty_cup_rgb_regrasp_conveyor_v1", stages={})
    for stage, filename in (("localization","camera_model.json"),("recovery","retry_model.json"),("conveyor","belt_model.json")):
        folder=root/stage
        protocol=load(folder/"protocol.json")
        done=load(folder/"complete.json")
        journal=folder/"episodes.jsonl"
        require(sha(journal)==done["episodes_sha256"], f"{stage}: journal digest mismatch")
        rows=[json.loads(line) for line in journal.read_text("utf8").splitlines()]
        plan=protocol["settings"][stage]
        require(Counter((r["split"],r["mode"],r["seed"]) for r in rows)==Counter(expected(stage,plan)), f"{stage}: cases differ from plan")
        groups=defaultdict(list)
        for r in rows:
            groups[(r["split"],r["mode"])].append(r)
            if r["passed"]:
                require(not r["knocked"] and len(r["cups"])==len(r["sequence"]), "incomplete winning order")
                require(all(c["final_ok"] and c["stable"] and c["carry_ok"] and c["slot_error_mm"]<=8.000001
                            for c in r["cups"].values()), "invalid successful placement")
                require(all(d>.015 for d in r["bypass_m"].values()), "distractors did not bypass")
        data={f"{split}_{mode}":metrics(batch) for (split,mode),batch in groups.items()}
        for k,v in data.items():
            require(v["passed"]==done["groups"][k]["passes"], f"{stage}: pass count mismatch")
        detail=dict(orders=len(rows),groups=data,finished_utc=done["finished_utc"],
                    model_sha256=sha(folder/filename),sources=protocol["sources"])
        if stage in ("localization","recovery"):
            pairs=defaultdict(list)
            for r in rows:
                if r["split"]=="test":
                    pairs[r["seed"]].append(r)
            for pair in pairs.values():
                a,b=pair
                if "layout" in a and "layout" in b:
                    require((a["layout"],a["sequence"],a["command_bias_m"])==(b["layout"],b["sequence"],b["command_bias_m"]), "unpaired conditions")
                    require(all(abs(x-y)<.0005 for n,p in a["initial_xy"].items() for x,y in zip(p,b["initial_xy"][n])), "paired XY mismatch")
        if stage=="localization":
            samples=load(folder/"camera_samples.json")
            for split in ("calibration","validation"):
                require([r["seed"] for r in samples[split]]==plan[split],"camera split mismatch")
            require(not (set(plan["test"]) & set(plan["calibration"]+plan["validation"])), "camera split overlap")
            detail["calibration_orders"]=len(plan["calibration"])
            detail["validation_orders"]=len(plan["validation"])
            detail["validation_mean_mm"]=load(folder/filename)["validation_mean_mm"]
            detail["test_by_jitter"]={str(j):{m:metrics([r for r in groups[("test",m)] if r["jitter_mm"]==j])["passed"]
                                            for m in ("fixed","visual")} for j in (10,20,30)}
        elif stage=="conveyor":
            leads=Counter((r["intercept_lead_fraction"],r["seed"]) for r in groups["development","moving"] if "intercept_lead_fraction" in r)
            if len(leads)==len(plan["lead_candidates"])*len(plan["moving_development"]):
                require(all(count==1 for count in leads.values()),"duplicate moving development pair")
        result["stages"][stage]=detail
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    args=p.parse_args()
    text=json.dumps(review(args.study),indent=2,allow_nan=False)+"\n"
    destination=args.study/"reviewed.json"
    if destination.exists() and destination.read_text("utf8")!=text:
        raise ValueError("Reviewed results already exist with different contents")
    destination.write_text(text,encoding="utf8")
    print(destination)
