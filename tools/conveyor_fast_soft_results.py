"""Publish the December 5-7 post-grasp fast-transit and safe-2D conveyor evaluations."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_fast_soft_20261207.json"
PUBLIC_SHA = "3db295cbb2624ab69ab5bb1972df005d6e783280f148b607dedd2b476a553682"

ROUNDS = (
    (
        "r1_fast_gentle_v1",
        "conveyor_fast_soft_20261205_213809_007090",
        {
            "protocol.json": "dd197fccbf2b5df4c66ed2448d74de98f2858a4064679bbdc89e63b47f5070cd",
            "summary.json": "cecfcea771b5fb92edf5be26d16fa0bae3f96f168c1d50e7b2c8ef2df6a4ba51",
            "freeze.json": "610b934c40888ad295bae73202e4109c95e90aa6b923722958b722362bf9b151",
            "audit.json": "db2d54f886d7799cbfa96bdf80d9eaac9f32d08d347b2d5c7db3f8bad6193763",
        },
        False,
    ),
    (
        "r2_post_grasp_tuned_v1",
        "conveyor_fast_soft_20261207_115820_961807",
        {
            "protocol.json": "07150ec2ccc0444fa0111260d833a01f76273c178cab1b0c3659db78d7e18045",
            "summary.json": "1ab5e85feb56ec790c3571aa19975d5285f6f878b989930addcfbe8d8610a65c",
            "freeze.json": "2f4b483b123aa42c54f1c787df6cfd32061dd3dd720fac8c6826047ce482be13",
            "audit.json": "3052cdb5681218c16846d53cb2bf3567d39ae7e7d0d60524bc5cf05f996177be",
        },
        False,
    ),
    (
        "r3_fast_corridor_v3",
        "conveyor_fast_soft_20261207_121320_885240",
        {
            "protocol.json": "b2b41816bb011afb32cdad29123348f0315a955d2565a3780126a3a03f8b36f9",
            "summary.json": "42568440a68cae9ebe32e4b25c3165754aa28fa68c510e6030dc4578d70ce367",
            "freeze.json": "b1e0cd0df799cdc07fe19251d980db33d986326d3aae6acbe8dfa4d5118eae02",
            "audit.json": "a1b499055caf5d91702cd80e2959739ed1b32f9f48593a53024c708c6728295e",
        },
        False,
    ),
    (
        "r4_fast_settle_v4_nocorr",
        "conveyor_fast_soft_20261207_122827_278213",
        {
            "protocol.json": "e2e2c964cf6f45ffe8f306436d11675ce8f1574c2bf3fd37db5044ffb3642c3e",
            "summary.json": "7b5de6de9d61b41211010f8021f1040d7c9c00428df571c2ac6cc146105031c0",
            "freeze.json": "449e72c1de3e25b0dd84afbfe08c31bc9d7e58c54f2d6788fd6dac7af44f444f",
            "audit.json": "3bb13e3a7c9dad8785aa33504a98c785fc77760e8733dd6a397bf14acfb1969d",
        },
        False,
    ),
)

CONFIRM_DIR = "conveyor_fast_soft_confirm_20261207_124447_950399"
CONFIRM_DIGESTS = {
    "protocol.json": "b994f0bf0f5e5ee31de94ce4b62e818c9d89f45454d71f16f8b45a9efab09f7c",
    "summary.json": "25417a13ce15530d0cc84bd7e275b34e42c63155b29acffb4ed80676c2bda508",
    "audit.json": "bee05ce0e228246f6939d50b7b063cda7bcc70858b93be3b4587c999935b8384",
}

SMOKE_DIR = "conveyor_20261207_125427_336784"
SMOKE_SUMMARY_SHA = "be94b4ad33bb61b710b65b332603a18536e1ad7d151da9ad7000cfc342821e0c"
PROMOTED_CANDIDATE_SHA = "4f5c2213d57620672bfa8165e6973bf7d43190273cf9f6763cbeafdbce2a7df8"
PRIOR_DEFAULT_SHA = "278d030152bed294ed189da924e7e2e53755d4f9c9d11fc82f1e3ff0693a22ae"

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
        raise ValueError(f"Inconsistent fast-soft round records in {directory.name}")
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
        raise ValueError("Confirmation run records inconsistent")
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

    r4_audit = json.loads((runs / ROUNDS[3][1] / "audit.json").read_bytes())
    pooled_6 = {}
    for role in ("candidate", "active"):
        a1, a2 = r4_audit["eval_totals"][role], c_audit["totals"][role]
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
        raise ValueError("Promoted fast-soft default playback smoke check did not pass cleanly")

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
            "selected_round": "r4_fast_settle_v4_nocorr",
            "selected_profile": "fast_settle_v4_nocorr",
            "prior_default_sha256": PRIOR_DEFAULT_SHA,
            "promoted_default_sha256": PROMOTED_CANDIDATE_SHA,
            "criterion": "Frozen 3-order paired confirmation + pooled 6-order paired evaluation: all orders clear, pooled strict >= prior default, >=5% throughput gain.",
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
        raise ValueError("Unexpected public December 7 fast-soft conveyor aggregate")
