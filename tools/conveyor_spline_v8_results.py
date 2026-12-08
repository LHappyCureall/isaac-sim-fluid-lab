"""Publish the December 8 Hermite-through & per-(kind, row) settling conveyor evaluations (23.6+ strict/sim min)."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_spline_20261208.json"
PUBLIC_SHA = "496d8e12fc07b2d36140b65c85e3d782b5cfd90579c80f62cfdb0b4172bf58fc"

ROUNDS = (
    (
        "s7_spline_hermite_v7a",
        "conveyor_spline_20261208_093313_127767",
        {
            "protocol.json": "7877ed7ec33acee0349d3d00849ed6755956372a31d00a6fe29d23ac37a7a8f1",
            "summary.json": "b8dc96f47b95d0d7d56f4aefbdc29b622cd218552e129a0817ce22a23e80b0d0",
            "freeze.json": "bfa9c6b299c7a92d5b99db5dd5e25fa816fa71f350fe3eb3294b6c51487351e7",
            "audit.json": "adc62e73681fca6c0f20a2ad30a571d7f36ad21227235c2c34e976182bff5ff3",
        },
        False,
    ),
    (
        "s8_spline_rocket_v8a",
        "conveyor_spline_20261208_094906_455258",
        {
            "protocol.json": "bdcf08e786d3e1ac7fef3269e9dd068bd413b949518b7a84a0bfbadb9e12d761",
            "summary.json": "8112c0859c801248906f9fe746ff181859838e8f39b38a09ad6d1463d50acbb0",
            "freeze.json": "5753ad050df99a4ea92d395840477f9537a28dcc7b4f8335249730743c14400e",
            "audit.json": "56ade5a90a14d89cd209afcf9ec2426884f8cb291288dd4b2effb9eeed5b2892",
        },
        True,
    ),
)

CONFIRM_DIR = "conveyor_spline_v8_confirm_20261208_100529_461471"
CONFIRM_DIGESTS = {
    "protocol.json": "d8233c77c2f0737f2466c3d31a2c6ffa03c744d3d8e705825764e3032dc88bed",
    "summary.json": "ddabdb793133547605a8c9cc5c487a5a07fc276b29d38b53ceeec87c6a27ada4",
    "audit.json": "cc51a13cecb2c1f06562678cd5ea40c1b9645ef96512c83073ed8d0d21bc1ef6",
}

SMOKE_RUNS = (
    ("smoke_1", "conveyor_20261208_100429_623530", "108137c6dabc9f37414a118a1e393fd92cdde8b02ea684f3ac30425d34d4a7c9"),
    ("smoke_2", "conveyor_20261208_101256_629565", "05b4bc4cfab816bc52c6261c4e7cf8d8100de774439d0071332c0f13e70c5ef8"),
)
PROMOTED_CANDIDATE_SHA = "9f6e3d89ca364b9eece396ea2734dcaeb6a3a7736d930825e1127ef5823daf92"
PRIOR_DEFAULT_SHA = "1894038eb34810d97cdea24fb5d4d2e4735b86fce6b42a13c1557b555080562f"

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
        or bool(summary["promoted"]) != promoted_to_default
    ):
        raise ValueError(f"Inconsistent spline v8 round records in {directory.name}")
    for name, digest in protocol["sources"].items():
        verified(directory / "source_snapshot" / name, digest)

    eval_totals = {
        role: {key: round(row[key], 3) for key in TOTAL_FIELDS}
        for role, row in audit["eval_totals"].items()
    }
    held_out = {
        role: {key: round(row[key], 3) for key in TOTAL_FIELDS}
        for role, row in audit["test_totals"].items()
    }
    by_order = {}
    for stage in ("val", "test_a", "test_b"):
        row = audit["stages"][stage]["candidate"]
        by_order[stage] = {
            **{key: row["counts"][key] for key in ("pieces", "classified", "correct", "strict", "wrong", "single_lifts")},
            "physics_s": round(row["physics_s"], 3),
            "box_z_max_mm": row["z_max_mm"]["box"],
            "round_z_max_mm": row["z_max_mm"]["round"],
        }
    return {
        "verified_on": summary["completed_utc"][:10],
        "physical_orders": sum(len(roles) for roles in audit["stages"].values()),
        "physical_attempts": audit["attempts"],
        "pieces_per_order": protocol["pieces_per_order"],
        "selected": freeze["selected"],
        "candidate_sha256": freeze["candidate_sha256"],
        "single_round_gate_passed": summary["eligible"],
        "promoted_to_local_default": promoted_to_default,
        "eval_totals": eval_totals,
        "held_out_totals": held_out,
        "selected_by_order": by_order,
        "audit_sha256": digests["audit.json"],
    }


def prepare(workspace):
    runs = workspace / "training_lab/runs/tabletop_sorting"
    rounds = {}
    for label, dirname, digests, promoted in ROUNDS:
        rounds[label] = aggregate_round(runs / dirname, digests, promoted)

    c_dir = runs / CONFIRM_DIR
    c_rec = {name: json.loads(verified(c_dir / name, digest)) for name, digest in CONFIRM_DIGESTS.items()}
    c_audit, c_summary, c_proto = c_rec["audit.json"], c_rec["summary.json"], c_rec["protocol.json"]
    if (
        not c_summary["complete"]
        or not c_audit["audited"]
        or not c_summary["all_clear"]
        or c_proto["candidate_sha256"] != PROMOTED_CANDIDATE_SHA
        or c_proto["active_sha256"] != PRIOR_DEFAULT_SHA
    ):
        raise ValueError("Spline v8 confirmation run records inconsistent")
    for name, digest in c_proto["sources"].items():
        verified(c_dir / "source_snapshot" / name, digest)

    confirm_totals = {
        role: {key: round(row[key], 3) for key in TOTAL_FIELDS}
        for role, row in c_audit["totals"].items()
    }
    confirm_by_order = {}
    for stage in ("confirm_a", "confirm_b", "confirm_c"):
        confirm_by_order[stage] = {
            role: {
                **{key: c_audit["stages"][stage][role]["counts"][key] for key in ("pieces", "classified", "correct", "strict", "wrong", "single_lifts")},
                "physics_s": round(c_audit["stages"][stage][role]["physics_s"], 3),
                "box_z_max_mm": c_audit["stages"][stage][role]["z_max_mm"]["box"],
                "round_z_max_mm": c_audit["stages"][stage][role]["z_max_mm"]["round"],
            }
            for role in ("candidate", "active")
        }

    s8_audit = json.loads((runs / ROUNDS[-1][1] / "audit.json").read_bytes())
    pooled_6 = {}
    for role in ("candidate", "active"):
        a1, a2 = s8_audit["eval_totals"][role], c_audit["totals"][role]
        phys = round(a1["physics_s"] + a2["physics_s"], 3)
        pieces = a1["pieces"] + a2["pieces"]
        correct = a1["correct"] + a2["correct"]
        strict = a1["strict"] + a2["strict"]
        pooled_6[role] = {
            "pieces": pieces,
            "classified": a1["classified"] + a2["classified"],
            "single_lifts": a1["single_lifts"] + a2["single_lifts"],
            "correct": correct,
            "strict": strict,
            "wrong": a1["wrong"] + a2["wrong"],
            "physics_s": phys,
            "correct_per_sim_min": round(60 * correct / phys, 3),
            "strict_per_sim_min": round(60 * strict / phys, 3),
            "box_z_max_mm": max(a1["box_z_max_mm"], a2["box_z_max_mm"]),
            "round_z_max_mm": max(a1["round_z_max_mm"], a2["round_z_max_mm"]),
        }

    smoke_records = {}
    for label, dirname, digest in SMOKE_RUNS:
        smoke = json.loads(verified(runs / dirname / "summary.json", digest))
        if not smoke["finished"] or smoke["model_sha256"] != PROMOTED_CANDIDATE_SHA:
            raise ValueError(f"Smoke run {label} did not load promoted spline v8 default")
        smoke_records[label] = {
            "pieces": smoke["pieces"],
            "classified": smoke["classified"],
            "correct": smoke["correct"],
            "strict": smoke["strict"],
            "wrong": smoke["wrong"],
            "multi_lifts": smoke["multi_lifts"],
            "physics_s": smoke["physics_s"],
            "early_confirmed": smoke["perception"]["early_confirmed"],
            "max_idle_error_m": round(smoke["travel"]["max_idle_error_m"], 6),
            "summary_sha256": digest,
        }
    if smoke_records["smoke_2"]["strict"] != smoke_records["smoke_2"]["pieces"]:
        raise ValueError("Second default playback smoke check did not achieve full strict pass")

    report = {
        "task": "simulated_rolling_conveyor_round_vs_box",
        "verified_on": "2026-12-08",
        "total_audited_formal_physical_attempts": sum(r["physical_attempts"] for r in rounds.values()) + c_audit["attempts"],
        "rounds": rounds,
        "frozen_confirmation_3_orders": {
            "verified_on": c_summary["completed_utc"][:10],
            "physical_orders": 6,
            "physical_attempts": c_audit["attempts"],
            "selected": c_proto["selected"],
            "candidate_sha256": PROMOTED_CANDIDATE_SHA,
            "prior_default_sha256": PRIOR_DEFAULT_SHA,
            "totals": confirm_totals,
            "by_order": confirm_by_order,
            "all_clear": True,
            "audit_sha256": CONFIRM_DIGESTS["audit.json"],
        },
        "pooled_6_paired_eval_orders": pooled_6,
        "local_default_promotion": {
            "selected_round": "s8_spline_rocket_v8a",
            "selected_profile": "spline_rocket_v8a",
            "prior_default_sha256": PRIOR_DEFAULT_SHA,
            "promoted_default_sha256": PROMOTED_CANDIDATE_SHA,
            "criterion": "Automatic single-round formal evolutionary gate vs spline_reach_v6c followed by frozen 3-order independent paired confirmation.",
            "default_entry_smoke_tests": smoke_records,
        },
    }
    return RESULT, serialize(report)


def check(repo):
    payload = json.loads((repo / RESULT).read_bytes())
    if hashlib.sha256(serialize(payload)).hexdigest() != PUBLIC_SHA:
        raise ValueError("Unexpected public December 8 spline v8 conveyor aggregate")
