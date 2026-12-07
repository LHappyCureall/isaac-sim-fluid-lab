"""Publish the December 7 spline-transit & Row-2 reach conveyor evaluations (21.6+ strict/sim min)."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_spline_20261207.json"
PUBLIC_SHA = "7231b5ed20fea7f57506cbc517375614576448a5ac7f05e9bad1b4ff114bf9bf"

ROUNDS = (
    (
        "s1_spline_steady_v1",
        "conveyor_spline_20261207_155528_452046",
        {
            "protocol.json": "d1e0702aeee3d373fce09b3bb4bc11bd5a8fd6b7013830624d4f8152569017b7",
            "summary.json": "9dd2f77387a770242beef97a17c40ec6bab4fa38fe7bc832db8cf9fc5e10d7cc",
            "freeze.json": "7857c3006b7acc71449acf4dafd39ca13afc374dc10e890dcbecceb10927ef53",
            "audit.json": "d0dc4ab4f06f67b12477f76855bcb19a97104607dfe34800dad0c422ee531edb",
        },
        False,
    ),
    (
        "s2_spline_fast_v2c",
        "conveyor_spline_20261207_161016_958284",
        {
            "protocol.json": "ee657b260240d5560b0e2dc15acc87a03ca435ea83161db200b93cb5cd45a1ee",
            "summary.json": "0a93dece370b221795210ad2b16429378b98ea5644b9840eb496cf82d228ac8c",
            "freeze.json": "0ccc31181b5c34c090be5e5903443556030482c8fef93e07534f54889342f5ca",
            "audit.json": "77e9f1bbe4c1d8f51db1cd125718d35fb973c11c354ed3bd0925bdc27524ee09",
        },
        False,
    ),
    (
        "s3_spline_gold_v3a",
        "conveyor_spline_20261207_162610_470209",
        {
            "protocol.json": "67090069310e6ec6ffd6aa171325c9e806c75909ce78148207a467277197ea1d",
            "summary.json": "b61fd6775d866925e852f310d50146d897a2ebe5e067de51702c72773d6d9c70",
            "freeze.json": "3282d9a21cd0ba7786b149e237ccf10d342d4cbb0559c12f9500910f11ff7e22",
            "audit.json": "6c53633f0d33e5a1a1becf31338e506ba44b12870674820abd0590f437da2e26",
        },
        False,
    ),
    (
        "s4_spline_pure_v4b",
        "conveyor_spline_20261207_164217_485961",
        {
            "protocol.json": "158b153445d537332fc37776531a6534a93c35872de7cc7bacda0b2aa44e4b13",
            "summary.json": "fa801a767e443d0fe1e07502316d2ce19da6bfc0566587863598816193222057",
            "freeze.json": "e980cb8906d5fa51562a2890cc7d5aedca62abe420e4c8ad6730524ca6f81f68",
            "audit.json": "4caba8c922193bfb81c186cf20144a93dd48cff8f4b619fb4b6a420da4da2f14",
        },
        False,
    ),
    (
        "s6_spline_reach_v6c",
        "conveyor_spline_20261207_171547_683516",
        {
            "protocol.json": "53bb748104f99572bc4258591a8b3aa982a8c8cc5522619347cf44658080074c",
            "summary.json": "8b20ff7ca87a82d0b1866e1047e3515d3111416cfe109a4c1f75f77894d63f58",
            "freeze.json": "23e602d6f4d1e3a83d4037d7e5eb55035d017ce34c2f6940328eaadd14c02008",
            "audit.json": "cd2d5cdb5171d37ac5963cdd8ec6a2d2427de0a8a08500a463583c0bf575cce1",
        },
        True,
    ),
)

CONFIRM_DIR = "conveyor_spline_confirm_20261207_173537_916875"
CONFIRM_DIGESTS = {
    "protocol.json": "c9f0cce34373799ff67a842fc27b19e1dbbaecbf606850a967a70d9190536e48",
    "summary.json": "39224c920bc98ddfe36c20b9e6da9fb4fc40ca8990e64ca8b3866a78a27da3b6",
    "audit.json": "87e061c3bb2b9a3afc1fd93b9c227c3bf4b331b55377aa729666453d0f6da252",
}

SMOKE_DIR = "conveyor_20261207_173116_014458"
SMOKE_SUMMARY_SHA = "394fe2b5b5d4371d37bae08471df1247230cc7adeecfea0cad9e93c6300c6940"
PROMOTED_CANDIDATE_SHA = "1894038eb34810d97cdea24fb5d4d2e4735b86fce6b42a13c1557b555080562f"
PRIOR_DEFAULT_SHA = "6ffdbbde6fa10aa714c7869a0cfc8eb92d7e877aa3de13c33b127da4e599cabd"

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
        raise ValueError(f"Inconsistent spline round records in {directory.name}")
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
        raise ValueError("Spline confirmation run records inconsistent")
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

    s6_audit = json.loads((runs / ROUNDS[-1][1] / "audit.json").read_bytes())
    pooled_6 = {}
    for role in ("candidate", "active"):
        a1, a2 = s6_audit["eval_totals"][role], c_audit["totals"][role]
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
        raise ValueError("Promoted spline default playback smoke check did not pass cleanly")

    report = {
        "task": "simulated_rolling_conveyor_round_vs_box",
        "verified_on": "2026-12-07",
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
            "selected_round": "s6_spline_reach_v6c",
            "selected_profile": "spline_reach_v6c",
            "prior_default_sha256": PRIOR_DEFAULT_SHA,
            "promoted_default_sha256": PROMOTED_CANDIDATE_SHA,
            "criterion": "Automatic single-round formal evolutionary gate (all 3 eval orders clear, 100% single lifts, pooled eval strict >= max(130, active), test strict >= active, >=5% throughput gain) followed by frozen 3-order independent paired confirmation.",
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
        raise ValueError("Unexpected public December 7 spline conveyor aggregate")
