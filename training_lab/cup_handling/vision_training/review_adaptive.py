"""Audit a completed adaptive grasp round directly from its local order journals."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from regrasp_policy import fit_policy, correction


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def require(valid, why):
    if not valid:
        raise ValueError(why)


def review(out):
    complete = read(out / "complete.json")
    plan = read(out / "protocol.json")
    freeze = read(out / "freeze.json")
    candidate = read(out / "candidate.json")
    require(sha(out/"candidate.json") == freeze["candidate_sha"] == complete["candidate_sha"], "candidate bytes changed")
    require(sha(out/"training.jsonl") == complete["training_sha"] and sha(out/"paired.jsonl") == complete["paired_sha"], "changed orders")
    require(plan["started_utc"] <= freeze["utc"] <= complete["finished_utc"], "freeze time")
    require(plan["signature"] == complete["signature"] and freeze["parent"] == plan["parent"], "lineage")
    parent = None if plan["parent"] == "original_contact_retry" else read(out.parent/plan["parent"]/"candidate.json")
    previous = [row for name in plan["history"] for row in lines(out.parent/name/"training.jsonl")]
    train = lines(out/"training.jsonl")
    paired = lines(out/"paired.jsonl")
    splits = plan["seeds"]
    all_seeds = [n for ids in splits.values() for n in ids]
    require(len(all_seeds) == len(set(all_seeds)), "overlapping splits")
    require([r["seed"] for r in train] == splits["train"], "training cases")
    require(all(r["split"] == "train" for r in previous+train), "non-training labels")
    samples = [s for r in previous+train for s in r["training_samples"]]
    fit = fit_policy(samples)
    require(np.allclose(fit["matrix"],candidate["matrix"]) and fit["threshold_mm"] == candidate["threshold_mm"], "refit from training only")
    require(len(samples) == complete["cumulative_samples"] == candidate["training_samples"], "sample count")
    groups = {}
    for split in ("validation", "test"):
        group = groups[split] = {}
        for role, model in (("candidate", candidate), ("parent",parent)):
            rows = [r for r in paired if (r["split"],r["role"]) == (split,role)]
            require([r["seed"] for r in rows] == splits[split], "missing or duplicate orders")
            passes, tips, placed, adjustments, retries = 0, 0, 0, 0, 0
            for r in rows:
                require(not r["training_samples"], "evaluation labels in learning data")
                ok = []
                for c in r["cups"].values():
                    ok.append(c["stable"] and c["carry_ok"] and c["final_ok"])
                    require(c["slot_error_mm"] <= 8.00001 or not ok[-1], "false placement")
                    for a in c["attempts"]:
                        for key in ("actual_lift_mm","probe_n"):
                            require(math.isfinite(a[key]), "nonfinite probe")
                        expected = correction(model, np.asarray(a["rgb_minus_tcp_mm"]))
                        require(np.allclose(expected,a["adjustment_mm"]), "incorrect executed correction")
                        adjustments += int(any(a["adjustment_mm"]))
                        retries += int(a["retry"])
                passed = len(ok)==3 and all(ok) and not r["knocked"]
                require(bool(passed) == r["passed"], "false order classification")
                placed += sum(ok)
                passes += int(passed)
                tips += int(bool(r["knocked"]))
            metrics = dict(orders=len(rows), passed=passes, tipped=tips, placed=placed, corrected=adjustments, retries=retries,
                           mean_physics_s=round(sum(r["physics_s"] for r in rows)/len(rows),3),
                           mean_wall_s=round(sum(r["wall_s"] for r in rows)/len(rows),3))
            require(metrics == complete["groups"][split][role], "summary mismatch")
            group[role] = metrics
        for seed in splits[split]:
            a,b = [r for r in paired if r["seed"]==seed]
            require((a["layout"],a["sequence"],a["command_bias_m"]) == (b["layout"],b["sequence"],b["command_bias_m"]), "unpaired conditions")
    require(len(paired)==2*(len(splits["validation"])+len(splits["test"])), "unexpected episodes")
    passed_gate = all(g["candidate"]["passed"] > g["parent"]["passed"] and
                      g["candidate"]["tipped"] < g["parent"]["tipped"] for g in groups.values())
    require(complete["promoted"] == passed_gate, "promotion mismatch")
    return dict(protocol="adaptive_rgb_fk_regrasp_v1", run=out.name, started_utc=plan["started_utc"],
                finished_utc=complete["finished_utc"], training_orders=len(train), prior_samples=complete["prior_samples"],
                fitted_first_approaches=len(samples), adverse_first_approaches=candidate["failed_first_attempts"],
                threshold_mm=candidate["threshold_mm"], parent=plan["parent"], radius_range_mm=[0,29],
                candidate_sha=complete["candidate_sha"], order_journal_sha=complete["paired_sha"],
                combined_orders=len(train)+len(paired), groups=groups, promoted=passed_gate)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    parser.add_argument("--save", action="store_true")
    args=parser.parse_args()
    summary=review(args.round)
    output=json.dumps(summary,indent=2,allow_nan=False)
    if args.save:
        path=args.round/"reviewed.json"
        if path.exists() and read(path)!=summary:
            raise ValueError("Saved review differs")
        if not path.exists():
            path.write_text(output+"\n",encoding="utf8")
    print(output)
