"""Publish the four December 5 2D-landing and dome-refinement conveyor evaluations."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_landing_2d_20261205.json"
PUBLIC_SHA = "9d6b868e0544c66480a74ba3328dac08d4674c70f955403de3adfa083b1f1360"

ROUNDS = (
    (
        "v1_spread_2d",
        "conveyor_landing_2d_20261205_192849_905506",
        {
            "protocol.json": "372003a6437540bb8d0a86f9b7787abafa9cddda31243eb4f6c5936a03e3bf44",
            "summary.json": "87a23e8e7396953bb36fcab6906450c550abf8277f82bfc81a11b98729e04595",
            "freeze.json": "dcbc11dbd9ad407849165f5608a54909cf4fd5c0f8000fee18faeab63af73775",
            "audit.json": "dc5a90419bb7d095a4ecb5e6accbf923f3b97dd6847e792eafc10bf67010f31c",
        },
        False,
    ),
    (
        "v2_gentle_2d",
        "conveyor_landing_2d_20261205_195114_407313",
        {
            "protocol.json": "a2a642b6077caeeb33f8404ca233d037b0870ea92a841936f34ef307f79f206c",
            "summary.json": "b44e7cf3227e4b4238abf36e7eddad4ac062157a95ef1fa6da993fcd675cfa1f",
            "freeze.json": "40230da93e3599941dc9a77b7496a33d08a7685f3f6a0f47bc4d116bf25fe725",
            "audit.json": "836526faefec4ffc0cc97ef4e45962d1afe9e80a38ac54a355e8f2a3b31eed66",
        },
        True,
    ),
    (
        "v3_gentle_2d_v3",
        "conveyor_landing_2d_20261205_201258_469197",
        {
            "protocol.json": "7196ad5f690072e9763b105c3c8736e996bdc12ac223de33225afaba4b86c17a",
            "summary.json": "26b56e0f10ba48c86846626c37eb4c9a869647c1abf12cad29bcf05c296b550d",
            "freeze.json": "09eeff1a374ba0878f94316dcf6ce3d2543867582de529a53a4a05ecb07694c8",
            "audit.json": "b0c187a8ddac5dce7aa9024252c137e7aa17ceb9f29fccd877a33ab503c79fc4",
        },
        False,
    ),
    (
        "v4_corridor_2d_v4",
        "conveyor_landing_2d_20261205_203621_629124",
        {
            "protocol.json": "27bfc441d3c222e5c23c906b5bd6d2796bef845c8648ca04afec3cb847699927",
            "summary.json": "7eb469eff61e9ed819631aa1f12311d6ee868a755cc8d35b9e9825a7a9385c8e",
            "freeze.json": "99e11898341459e024c06d3a6339905c2836ba675b4ec1a4cdf4f75da343fac7",
            "audit.json": "3524e9c9857bb854f1e398e7f6dd3cf7d443dc86cc937fd7811be291326235cf",
        },
        False,
    ),
)

SMOKE_DIR = "conveyor_20261205_210612_852750"
SMOKE_SUMMARY_SHA = "121b91a85ccbf98ef83620f101fd4b2424bbb31df5b7e0d827f0230ce645d982"
PROMOTED_CANDIDATE_SHA = "278d030152bed294ed189da924e7e2e53755d4f9c9d11fc82f1e3ff0693a22ae"
PRIOR_DEFAULT_SHA = "f26b702a51ac4f586ed0ef96e3b28881e56c892fbe670ea2c02155a3ad477fa1"

TOTAL_FIELDS = (
    "pieces",
    "classified",
    "correct",
    "strict",
    "wrong",
    "single_lifts",
    "multi_lifts",
    "physics_s",
    "wall_s",
    "correct_per_sim_min",
    "strict_per_sim_min",
    "box_z_max_mm",
    "round_z_max_mm",
)


def aggregate_round(directory, digests, promoted_to_default):
    records = {name: json.loads(verified(directory / name, digest)) for name, digest in digests.items()}
    audit, summary, freeze, protocol = (
        records["audit.json"],
        records["summary.json"],
        records["freeze.json"],
        records["protocol.json"],
    )
    if (
        not summary["complete"]
        or not audit["audited"]
        or summary["attempts"] != audit["attempts"]
        or summary["selected"] != freeze["selected"]
        or freeze["selected"] != audit["selected"]
        or summary["candidate_sha256"] != freeze["candidate_sha256"]
        or freeze["candidate_sha256"] != audit["candidate_sha256"]
    ):
        raise ValueError(f"Inconsistent 2D landing round records in {directory.name}")
    for name, digest in protocol["sources"].items():
        verified(directory / "source_snapshot" / name, digest)

    held_out = {}
    for role, row in audit["test_totals"].items():
        if row["pieces"] != 88:
            raise ValueError("Expected two 44-piece held-out orders per role")
        held_out[role] = {key: round(row[key], 3) for key in TOTAL_FIELDS}

    by_order = {}
    failure_shapes = {}
    for stage in ("val", "test_a", "test_b"):
        row = audit["stages"][stage]["candidate"]
        by_order[stage] = {
            **{key: row["counts"][key] for key in ("pieces", "classified", "correct", "strict", "wrong")},
            "physics_s": round(row["physics_s"], 3),
            "box_z_max_mm": row["z_max_mm"]["box"],
            "round_z_max_mm": row["z_max_mm"]["round"],
        }
        if stage != "val":
            for failure in row["failures"]:
                reasons = "+".join(failure["reasons"])
                bucket = failure_shapes.setdefault(reasons, {})
                sku = failure["sku"]
                bucket[sku] = bucket.get(sku, 0) + 1

    return {
        "verified_on": summary["completed_utc"][:10],
        "physical_orders": sum(len(roles) for roles in audit["stages"].values()),
        "physical_attempts": audit["attempts"],
        "pieces_per_order": protocol["pieces_per_order"],
        "selected": freeze["selected"],
        "candidate_sha256": freeze["candidate_sha256"],
        "all_132_strict_gate": summary["eligible"],
        "promoted_to_local_default": promoted_to_default,
        "held_out_totals": held_out,
        "selected_by_order": by_order,
        "held_out_selected_strict_failures": failure_shapes,
        "audit_sha256": digests["audit.json"],
    }


def prepare(workspace):
    runs = workspace / "training_lab/runs/tabletop_sorting"
    rounds = {}
    for label, dirname, digests, promoted in ROUNDS:
        rounds[label] = aggregate_round(runs / dirname, digests, promoted)

    smoke = json.loads(verified(runs / SMOKE_DIR / "summary.json", SMOKE_SUMMARY_SHA))
    if (
        not smoke["finished"]
        or smoke["model_sha256"] != PROMOTED_CANDIDATE_SHA
        or smoke["strict"] != smoke["pieces"]
    ):
        raise ValueError("Promoted default playback smoke check did not pass cleanly")

    pooled_eval = {}
    for role in ("candidate", "parent", "active"):
        totals = {"pieces": 0, "classified": 0, "correct": 0, "strict": 0, "wrong": 0, "physics_s": 0.0}
        for _, dirname, digests, _ in ROUNDS:
            audit = json.loads((runs / dirname / "audit.json").read_bytes())
            row = audit["eval_totals"][role]
            for key in ("pieces", "classified", "correct", "strict", "wrong"):
                totals[key] += row[key]
            totals["physics_s"] += row["physics_s"]
        totals["physics_s"] = round(totals["physics_s"], 3)
        totals["strict_per_sim_min"] = round(60 * totals["strict"] / totals["physics_s"], 3)
        pooled_eval[role] = totals

    report = {
        "task": "simulated_rolling_conveyor_round_vs_box",
        "verified_on": "2026-12-05",
        "total_formal_physical_attempts": sum(r["physical_attempts"] for r in rounds.values()),
        "rounds": rounds,
        "pooled_12_eval_orders": pooled_eval,
        "local_default_promotion": {
            "selected_round": "v2_gentle_2d",
            "selected_profile": "gentle_2d",
            "prior_default_sha256": PRIOR_DEFAULT_SHA,
            "promoted_default_sha256": PROMOTED_CANDIDATE_SHA,
            "criterion": "Paired non-regression on val, test_a, test_b with clear motion and strict/throughput improvement over prior default.",
            "default_entry_smoke_test": {
                "pieces": smoke["pieces"],
                "classified": smoke["classified"],
                "correct": smoke["correct"],
                "strict": smoke["strict"],
                "wrong": smoke["wrong"],
                "multi_lifts": smoke["multi_lifts"],
                "physics_s": smoke["physics_s"],
                "early_confirmed": smoke["perception"]["early_confirmed"],
                "summary_sha256": SMOKE_SUMMARY_SHA,
            },
        },
    }
    return RESULT, serialize(report)


def check(repo):
    payload = json.loads((repo / RESULT).read_bytes())
    if hashlib.sha256(serialize(payload)).hexdigest() != PUBLIC_SHA:
        raise ValueError("Unexpected public December 5 conveyor aggregate")
