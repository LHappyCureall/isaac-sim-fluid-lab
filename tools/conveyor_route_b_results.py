"""Publish the December 8 Route B evaluations (visual depth settling, zero-mean residual tossing, C1 Hermite approach, 26.3+ strict/sim min)."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_route_b_20261208.json"
PUBLIC_SHA = "11093f440e9fec13cfd61f50706e70016097f6281c87987aa33ee98f4bfd03cc"

TRAIN_DIR = "conveyor_route_b_20261208_122635_533859"
TRAIN_DIGESTS = {
    "protocol.json": "a55045cca97b2f1cbb36deffcfcba9fb12f8abacc794afa1ec58e103ffc65951",
    "freeze.json": "a52ede2f19d600f19326d1303836bf797b4269a77c8be663294c09c1424dd047",
    "audit.json": "d5a184fab9bcc38a150a5d8fe4e5ad75c899b27365d0ae89a95b078ca8d4d9af",
}

CONFIRM_DIR = "conveyor_route_b_confirm_20261208_124450_126776"
CONFIRM_AUDIT_SHA = "d33a44d9a9fc893653b5848b51b2b5bd664e229573d5ec68f5ae1c40508a377d"

SMOKE_RUNS = (
    ("smoke_1", "conveyor_20261208_125540_201157", "caadd0c2d1c27043225811d393c3a28751b8910d46041f6355a36cf58012454c"),
    ("smoke_2", "conveyor_20261208_125627_499259", "8985c5c19cf57d18ef2b806bc11cc462e6c92f0d7498ec111470aab0c17ab47b"),
)

PROMOTED_CANDIDATE_SHA = "7febb8f991e416ae4e8cea76b332e30c2c78c1f55f56136f730ab57d360a4faf"
PRIOR_DEFAULT_SHA = "9f6e3d89ca364b9eece396ea2734dcaeb6a3a7736d930825e1127ef5823daf92"

SUMMARY_FIELDS = (
    "pieces",
    "classified",
    "correct",
    "strict",
    "wrong",
    "single_lifts",
    "multi_lifts",
    "physics_s",
    "correct_per_sim_min",
    "strict_per_sim_min",
)


def _compact_totals(row):
    out = {}
    for key in SUMMARY_FIELDS:
        if key in row:
            out[key] = round(row[key], 3) if isinstance(row[key], float) else int(row[key])
    return out


def _compact_order(trial):
    s = trial["summary"]
    return {
        "pieces": int(s["pieces"]),
        "classified": int(s["classified"]),
        "correct": int(s["correct"]),
        "strict": int(s["strict"]),
        "wrong": int(s["wrong"]),
        "single_lifts": int(s["single_lifts"]),
        "contacts": int(s["travel"]["contact_picks"]),
        "physics_s": round(float(s["physics_s"]), 3),
        "strict_per_sim_min": round(60.0 * s["strict"] / s["physics_s"], 3),
    }


def prepare(workspace):
    runs = workspace / "training_lab/runs/tabletop_sorting"
    t_dir = runs / TRAIN_DIR
    t_rec = {name: json.loads(verified(t_dir / name, digest)) for name, digest in TRAIN_DIGESTS.items()}
    t_proto, t_freeze, t_audit = t_rec["protocol.json"], t_rec["freeze.json"], t_rec["audit.json"]

    if (
        t_freeze["selected"] != t_audit["selected"]
        or t_freeze["candidate_sha256"] != PROMOTED_CANDIDATE_SHA
        or t_audit["candidate_sha256"] != PROMOTED_CANDIDATE_SHA
        or t_proto["active_sha256"] != PRIOR_DEFAULT_SHA
    ):
        raise ValueError("Route B training run records inconsistent")
    for name, digest in t_proto["sources"].items():
        verified(t_dir / "source_snapshot" / name, digest)

    c_dir = runs / CONFIRM_DIR
    c_audit = json.loads(verified(c_dir / "confirm_audit.json", CONFIRM_AUDIT_SHA))
    if (
        not c_audit["all_confirm_clear"]
        or not c_audit["all_xfer_clear"]
        or c_audit["candidate_sha256"] != PROMOTED_CANDIDATE_SHA
        or c_audit["prior_default_sha256"] != PRIOR_DEFAULT_SHA
    ):
        raise ValueError("Route B confirmation / zero-shot records inconsistent")

    smokes = {}
    for label, dirname, digest in SMOKE_RUNS:
        s = json.loads(verified(runs / dirname / "summary.json", digest))
        if s["model_sha256"] != PROMOTED_CANDIDATE_SHA:
            raise ValueError(f"Smoke test {label} did not run promoted Route B checkpoint")
        smokes[label] = {
            "pieces": int(s["pieces"]),
            "classified": int(s["classified"]),
            "correct": int(s["correct"]),
            "strict": int(s["strict"]),
            "wrong": int(s["wrong"]),
            "single_lifts": int(s["single_lifts"]),
            "multi_lifts": int(s["multi_lifts"]),
            "contacts": int(s["travel"]["contact_picks"]),
            "physics_s": round(float(s["physics_s"]), 3),
            "strict_per_sim_min": round(60.0 * s["strict"] / s["physics_s"], 3),
            "early_confirmed": int(s["perception"]["early_confirmed"]),
            "max_idle_error_m": round(float(s["travel"]["max_idle_error_m"]), 6),
            "summary_sha256": digest,
        }

    payload = {
        "verified_on": t_audit["verified_utc"][:10],
        "selected_profile": t_freeze["selected"],
        "promoted_default_sha256": PROMOTED_CANDIDATE_SHA,
        "prior_default_sha256": PRIOR_DEFAULT_SHA,
        "training_run": {
            "physical_orders": int(t_proto["physical_orders"]),
            "physical_attempts": int(t_proto["attempts"]),
            "pieces_per_order": int(t_proto["pieces_per_order"]),
            "residual_dev_sources": int(t_proto["residual_dev_sources"]),
            "residual_cv_summary": t_proto["residual_cv_summary"],
            "audit_sha256": TRAIN_DIGESTS["audit.json"],
            "dev_by_order": {
                stage: {role: _compact_order(t_audit["trials"][stage][role]) for role in t_audit["trials"][stage]}
                for stage in ("dev_a", "dev_b")
            },
            "eval_by_order": {
                stage: {role: _compact_order(t_audit["trials"][stage][role]) for role in ("active", "candidate")}
                for stage in ("val", "test_a", "test_b")
            },
            "eval_totals": {role: _compact_totals(t_audit["eval_totals"][role]) for role in ("active", "candidate")},
        },
        "frozen_confirmation_3_orders": {
            "verified_on": c_audit["verified_utc"][:10],
            "all_clear": bool(c_audit["all_confirm_clear"]),
            "physical_orders": 6,
            "physical_attempts": 264,
            "audit_sha256": CONFIRM_AUDIT_SHA,
            "by_order": {
                stage: {role: _compact_order(c_audit["confirm_trials"][stage][role]) for role in ("active", "candidate")}
                for stage in ("confirm_a", "confirm_b", "confirm_c")
            },
            "totals": {role: _compact_totals(c_audit["confirm_totals"][role]) for role in ("active", "candidate")},
        },
        "pooled_6_paired_eval_orders": {
            role: _compact_totals(c_audit["pooled_6_order_totals"][role]) for role in ("active", "candidate")
        },
        "zeroshot_unseen_8_shapes_6_orders": {
            "description": "Residual velocity model fitted strictly on the 36 base SKUs (excluding all 8 EXTRA_STOCK transfer shapes) and paired against spline_rocket_v8a across 6 independent seeds (48 unseen picks per role).",
            "zeroshot_base36_sha256": c_audit["zeroshot_base36_sha256"],
            "all_clear": bool(c_audit["all_xfer_clear"]),
            "physical_orders": 12,
            "physical_attempts": 96,
            "by_order": {
                stage: {role: _compact_order(c_audit["xfer_trials"][stage][role]) for role in ("active", "zeroshot")}
                for stage in ("xfer_1", "xfer_2", "xfer_3", "xfer_4", "xfer_5", "xfer_6")
            },
            "totals": {role: _compact_totals(c_audit["zeroshot_transfer_totals"][role]) for role in ("active", "zeroshot")},
        },
        "local_default_promotion": {
            "selected_profile": t_freeze["selected"],
            "promoted_default_sha256": PROMOTED_CANDIDATE_SHA,
            "prior_default_sha256": PRIOR_DEFAULT_SHA,
            "default_entry_smoke_tests": smokes,
        },
    }
    raw = serialize(payload)
    if PUBLIC_SHA is not None and hashlib.sha256(raw).hexdigest() != PUBLIC_SHA:
        raise ValueError(f"Generated {RESULT} digest changed: {hashlib.sha256(raw).hexdigest()}")
    return RESULT, raw


def check(repo):
    raw = (repo / RESULT).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    if PUBLIC_SHA is not None and digest != PUBLIC_SHA:
        raise ValueError(f"Changed published {RESULT}: {digest}")
    data = json.loads(raw)
    assert data["selected_profile"] == "rb_hermite_vis_resid_v3b"
    assert data["promoted_default_sha256"] == PROMOTED_CANDIDATE_SHA
    assert data["prior_default_sha256"] == PRIOR_DEFAULT_SHA
    p_cand = data["pooled_6_paired_eval_orders"]["candidate"]
    p_act = data["pooled_6_paired_eval_orders"]["active"]
    assert p_cand["pieces"] == p_act["pieces"] == 264
    assert p_cand["single_lifts"] == 264 and p_cand["wrong"] == 0 and p_cand["multi_lifts"] == 0
    assert p_cand["strict"] >= 260 and p_cand["strict_per_sim_min"] > p_act["strict_per_sim_min"] * 1.10
    z_cand = data["zeroshot_unseen_8_shapes_6_orders"]["totals"]["zeroshot"]
    z_act = data["zeroshot_unseen_8_shapes_6_orders"]["totals"]["active"]
    assert z_cand["pieces"] == z_act["pieces"] == 48
    assert z_cand["strict"] == 48 and z_cand["strict_per_sim_min"] > z_act["strict_per_sim_min"] * 1.13
    for label in ("smoke_1", "smoke_2"):
        s = data["local_default_promotion"]["default_entry_smoke_tests"][label]
        assert s["strict"] == s["pieces"] == 16 and s["contacts"] == 0
