"""Publish the two December 4 conveyor comparisons and their earlier physical baselines."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_landing_recovery_20261204.json"
PUBLIC_SHA = "f8ea807331e28e0e946d2b15153897bbf995596eb6e76da3973787854302b8d2"
LANDING = "conveyor_landing_choice_20261204_142622_176553"
RECOVERY = "conveyor_recovery_20261204_221139_946470"
LANDING_SHA = {
    "protocol.json": "c3557b3672e77dad4c6a77beba423ea72913036bdfc4d984806c8e0783c32e07",
    "summary.json": "51964c06cb4d2979afd04b5005f1c5f202dbaa35ffce769021dbbcbff7815c7a",
    "freeze.json": "b33ae886d6df6a7b552119107e036531646323a1a99db92cdac0aff2c50ae582",
    "landing_audit.json": "cd623772d6e68e2cabfbe3c6da6dee0623b542247c0004a09649cd2200949002",
}
RECOVERY_SHA = {
    "protocol.json": "14256e17e7ced2b55d4b9ffb8fca610860d3d764bf7374c123e2f202ac3e0019",
    "summary.json": "7d1afb6009680dbcb0345f0d6384ee472cc757b168e7a767af140f3e7ebef7c4",
    "freeze.json": "a0d00531daf4216ab03960e7f26c2b13a9d4e085b6ad560bb045c964637f7894",
    "audit.json": "7a25fd4e672d7e6d2652679d583c2c2733ae435a6d61ea5c5ef0c8b7b0e38d61",
}
TOTAL_FIELDS = ("pieces", "classified", "correct", "strict", "single_lifts", "multi_lifts",
                "physics_s", "wall_s", "strict_per_sim_min", "post_pick_x_mae_mm")
ACTION_FIELDS = ("early_frames", "early_confirmed", "early_confirmed_strict_fail", "wait_s",
                 "barrel_changes", "clearance_changes", "guarded_strict_pass")

# These earlier experiments finished around midnight. The prior comparison reused the current
# side of the refined evaluation. Its count therefore includes only the extra physical orders.
OUTLINE_DIR = "conveyor_outlines_20261203_232926_735698"
OUTLINE_AUDIT_SHA = "4588e686afa5083e188dff066a8bd5fb43ce7d100987556331dfd511a2615a94"
EARLIER_EVALUATIONS = (
    ("refined", "conveyor_refined_20261203_233816_415338", "independent_refined_conveyor_audit.json",
     "05e837435c9e365f8f3e5afe7695bef336abcd7b0eb5856577657b42c100eb5d", "performance"),
    ("prior_comparison", "prior_refined_comparison_20261203_233816_415338", "independent_prior_comparison_audit.json",
     "d9fdab7fdbd9e7454da2db8f76d69a11d0aa5548878887bc20ab207d6f8e4a76", "held_out"),
    ("brisk", "conveyor_fast_landing_20261203_233816_415338", "independent_fast_landing_audit.json",
     "05ca7b86aee2bad5a16095c036bc66b44fb7997804703a8ce24152b8ffbf4fc1", "metrics"),
)


def earlier_baselines(runs):
    directory = runs / OUTLINE_DIR
    capture = json.loads(verified(directory / "independent_outline_collection_audit.json", OUTLINE_AUDIT_SHA))
    captured = json.loads(verified(directory / "summary.json",
                                  "f0aa67f3a0c51beb594b02c94733acc24a7766e5cad9256cdb7fb8725a2d26e6"))
    if not capture["audit_passed"] or not captured["complete"] or capture["attempts"] != captured["attempts"]:
        raise ValueError("Incomplete outline collection")
    results = {"outline_collection": {"verified_on": captured["completed_utc"][:10],
                                      "new_physical_attempts": capture["attempts"], "training": capture["training"],
                                      "calibration": capture["calibration"], "audit_sha256": OUTLINE_AUDIT_SHA}}
    metrics = ("pieces", "classified", "correct", "strict", "physics_s", "wall_s")
    for key, directory, audit_name, digest, totals_key in EARLIER_EVALUATIONS:
        audit = json.loads(verified(runs / directory / audit_name, digest))
        summary_digest = audit.get("summary_sha256") or audit["completed_summary_sha256"]
        summary = json.loads(verified(runs / directory / "summary.json", summary_digest))
        if not audit["audit_passed"] or not summary["complete"]:
            raise ValueError(f"Incomplete conveyor baseline: {key}")
        results[key] = {
            "verified_on": summary["completed_utc"][:10],
            "new_physical_attempts": audit.get("physical_attempts", audit.get("additional_attempts")),
            "audit_sha256": digest,
            "held_out_totals": {role: {m: round(row[m], 3) for m in metrics}
                                for role, row in audit[totals_key].items()},
        }
        if "eligible" in audit:
            results[key]["eligible"] = audit["eligible"]
            results[key]["selected"] = audit["selected"]
    return results


def aggregate(directory, digests, audit_name, attempts, test_role):
    records = {name: json.loads(verified(directory / name, digest)) for name, digest in digests.items()}
    audit, summary, freeze = records[audit_name], records["summary.json"], records["freeze.json"]
    if (not summary["complete"] or not audit["audited"] or summary["attempts"] != attempts
            or audit["attempts"] != attempts or summary["gates"] != audit["gates"]
            or summary["selected"] != freeze["selected"] or freeze["selected"] != audit["selected"]
            or audit["freeze_sha256"] != digests["freeze.json"]
            or audit.get("manifest_sha256", audit.get("protocol_sha256")) != digests["protocol.json"]):
        raise ValueError("Inconsistent conveyor round, selection, or audit")
    for name, digest in records["protocol.json"]["sources"].items():
        verified(directory / "source_snapshot" / name, digest)

    totals = {}
    for role, row in audit["test_totals"].items():
        if row["pieces"] != 88:
            raise ValueError("Expected two 44-piece held-out orders per role")
        totals[role] = {key: round(row[key], 3) for key in TOTAL_FIELDS}
        if "actions" in row:
            totals[role]["actions"] = {key: round(row["actions"][key], 3) for key in ACTION_FIELDS}

    counts_by_order = {}
    failure_shapes = {}
    for stage in ("val", "test_a", "test_b"):
        row = audit["stages"][stage][test_role]
        counts_by_order[stage] = {key: row["counts"][key] for key in ("pieces", "classified", "correct", "strict")}
        if stage != "val":
            for failure in row["failures"]:
                reasons = "+".join(failure["reasons"])
                bucket = failure_shapes.setdefault(reasons, {})
                sku = failure["sku"]
                bucket[sku] = bucket.get(sku, 0) + 1

    return {
        "verified_on": summary["completed_utc"][:10],
        "physical_orders": sum(len(roles) for roles in audit["stages"].values()),
        "physical_attempts": attempts,
        "pieces_per_order": records["protocol.json"]["pieces_per_order"],
        "selected": freeze["selected"],
        "promoted": summary.get("promoted", summary.get("eligible")),
        "held_out_totals": totals,
        "selected_by_order": counts_by_order,
        "held_out_selected_strict_failures": failure_shapes,
        "audit_sha256": digests[audit_name],
    }


def prepare(workspace):
    runs = workspace / "training_lab/runs/tabletop_sorting"
    report = {
        "task": "simulated_rolling_conveyor_round_vs_box",
        "preceding_experiments": earlier_baselines(runs),
        "landing_choice": aggregate(runs / LANDING, LANDING_SHA, "landing_audit.json", 528, "candidate"),
        "recovery_and_early_scan": aggregate(runs / RECOVERY, RECOVERY_SHA, "audit.json", 704, "fast"),
    }
    return RESULT, serialize(report)


def check(repo):
    payload = json.loads((repo / RESULT).read_bytes())
    if hashlib.sha256(serialize(payload)).hexdigest() != PUBLIC_SHA:
        raise ValueError("Unexpected public December 4 conveyor aggregate")
