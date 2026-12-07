"""Publish the December 7 adaptive-approach hyper-transit conveyor evaluations."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_hyper_transit_20261207.json"
PUBLIC_SHA = "30da3167a9a47fdeaec10ac91aaa51fcbd80c453efba74b83d53e314bb5369ce"

ROUNDS = (
    (
        "h1_hyper_brisk_v1",
        "conveyor_fast_soft_20261207_131216_735295",
        {
            "protocol.json": "5feb38d226531ea961bad3ce516b016d9b928de552439b9e7823c2c29b88158f",
            "summary.json": "51071e34dbd6602e94ac06d9bb99de71c33a2aa209aa7922db9d5a2c171dec3f",
            "freeze.json": "d8acc4b83eec32d6644e6e1e3c8a8de86b5f8b3fade5ea45dbb33d8628663f5b",
            "audit.json": "29740734d786669c377ddd30e1af18addb923136350318eaaf09433544a72f2e",
        },
        False,
    ),
    (
        "h2_hyper_sprint_v2",
        "conveyor_fast_soft_20261207_133129_742673",
        {
            "protocol.json": "1f9f17e802fc9739376205e862f549849c83b92e351ec2d02eebf92686dbe600",
            "summary.json": "d0dc42599aefc5a23d2edff8d6f5979fa81479346a287e4c1ec8da7997c6212c",
            "freeze.json": "500a9e4ed92688e6c9f3749d660b96e83db6a0d7ee41dcad4e402e40b41649f3",
            "audit.json": "6a0fcb622cb98faf1133cae0e39fde35807251498f53ccc7c70fff7c5f427f6b",
        },
        False,
    ),
    (
        "h3_hyper_pure_a",
        "conveyor_fast_soft_20261207_134726_532584",
        {
            "protocol.json": "baf01ce5006b280784143f2a2665bcd9bf96dca0380583134ac2af3a318d544a",
            "summary.json": "2f63be8107d896e7630aa222973b5cfbb0d7ee9be7a4d984fe7118afc9c48ec0",
            "freeze.json": "688bc3db9dbb2347a2fb3ec355552ce08b4f5b0481f24b06c19730298cb6406a",
            "audit.json": "b322056fdd8d38eb07825b4b23a80354ebc726c1861161598611b32a8bf9b43d",
        },
        False,
    ),
)

CONFIRM_DIR = "conveyor_hyper_confirm_20261207_140145_657147"
CONFIRM_DIGESTS = {
    "protocol.json": "0451d15d4cca5bd1c4c1b36ca1d97258f82194686c0da7f17b9ac0a4247cb2b4",
    "summary.json": "1e3113f6597fe83196b47e7943b5f65a34c2c99a00052eb1e13613e1f26c9215",
    "audit.json": "449bf680acd2d5dd92f8c7fe1a58dc913ca8cb0a03539d84e4cbb0260afa59e6",
}

SMOKE_DIR = "conveyor_20261207_141136_750350"
SMOKE_SUMMARY_SHA = "9b88d1773a6d2302b0b493628c6a44a07f25da80ba9cae9c61d640ac9365821f"
PROMOTED_CANDIDATE_SHA = "6ffdbbde6fa10aa714c7869a0cfc8eb92d7e877aa3de13c33b127da4e599cabd"
PRIOR_DEFAULT_SHA = "4f5c2213d57620672bfa8165e6973bf7d43190273cf9f6763cbeafdbce2a7df8"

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
        raise ValueError(f"Inconsistent hyper-transit round records in {directory.name}")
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
        or not c_summary["promoted"]
        or c_proto["candidate_sha256"] != PROMOTED_CANDIDATE_SHA
        or c_proto["active_sha256"] != PRIOR_DEFAULT_SHA
    ):
        raise ValueError("Hyper-transit confirmation run records inconsistent")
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

    h3_audit = json.loads((runs / ROUNDS[2][1] / "audit.json").read_bytes())
    pooled_6 = {}
    for role in ("candidate", "active"):
        a1, a2 = h3_audit["eval_totals"][role], c_audit["totals"][role]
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

    smoke = json.loads(verified(runs / SMOKE_DIR / "summary.json", SMOKE_SUMMARY_SHA))
    if (
        not smoke["finished"]
        or smoke["model_sha256"] != PROMOTED_CANDIDATE_SHA
        or smoke["strict"] != smoke["pieces"]
    ):
        raise ValueError("Promoted hyper-transit default playback smoke check did not pass cleanly")

    report = {
        "task": "simulated_rolling_conveyor_round_vs_box",
        "verified_on": "2026-12-07",
        "total_formal_physical_attempts": sum(r["physical_attempts"] for r in rounds.values()) + c_audit["attempts"],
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
            "promoted_to_local_default": True,
            "audit_sha256": CONFIRM_DIGESTS["audit.json"],
        },
        "pooled_6_paired_eval_orders": pooled_6,
        "local_default_promotion": {
            "selected_round": "h3_hyper_pure_a",
            "selected_profile": "hyper_pure_a",
            "prior_default_sha256": PRIOR_DEFAULT_SHA,
            "promoted_default_sha256": PROMOTED_CANDIDATE_SHA,
            "criterion": "Frozen 3-order paired confirmation + pooled 6-order paired evaluation: all orders clear, pooled strict >= prior default, >=12% throughput gain.",
            "default_entry_smoke_test": {
                "pieces": smoke["pieces"],
                "classified": smoke["classified"],
                "correct": smoke["correct"],
                "strict": smoke["strict"],
                "wrong": smoke["wrong"],
                "multi_lifts": smoke["multi_lifts"],
                "physics_s": smoke["physics_s"],
                "early_confirmed": smoke["perception"]["early_confirmed"],
                "max_idle_error_m": round(smoke["travel"]["max_idle_error_m"], 6),
                "summary_sha256": SMOKE_SUMMARY_SHA,
            },
        },
    }
    return RESULT, serialize(report)


def check(repo):
    payload = json.loads((repo / RESULT).read_bytes())
    if hashlib.sha256(serialize(payload)).hexdigest() != PUBLIC_SHA:
        raise ValueError("Unexpected public December 7 hyper-transit conveyor aggregate")
