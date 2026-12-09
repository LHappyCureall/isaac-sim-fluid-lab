"""Publish the December 9 Route B v8 evaluations (rb_turbo_v8c: 28.64 strict/sim min, 99.24%, 48/48 zero-shot)."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_route_b_v8_20261209.json"
PUBLIC_SHA = "8c5fe46a8bd7a07e578985e4bfb7ba33e510e20c5f304d96ab8315719bf862bf"

TRAIN_DIR = "conveyor_route_b_20261209_232435_675461"
TRAIN_DIGESTS = {
    "protocol.json": "1bc63f48b1c0e1eb9128921a59cbb764cc11369bacf4a94527ea018527e87d84",
    "freeze.json": "704da287768a88d33edd210066d52d94718f2079d2b0d013d5502e2be740d9b7",
    "audit.json": "a04217cda10d47e3a669c549c9830991f4041a03eb48815253238cbcfba51ebc",
}

CONFIRM_DIR = "conveyor_route_b_v8_confirm_20261209_234346_372148"
CONFIRM_AUDIT_SHA = "2d3952e06716c6cb07abc40595ff6de58162320600a28f8cbc8c2e737e6b7654"

SMOKE_RUNS = (
    ("smoke_1", "conveyor_20261209_235625_216048", "dbe43d969af31c86dfbb813d3c2cb6b22ef6a475908dde17a346ebe7d582be6e"),
    ("smoke_2", "conveyor_20261209_235710_740072", "843a9d6d839bbc8688b2c59b7b3471e9a24ce36162f20afd02d9a760a7ed4f89"),
)

PROMOTED_CANDIDATE_SHA = "91a433076df83ef5126f58638cd2d36291b271a94d150c2e4832bbf5c41cbf2d"
PRIOR_DEFAULT_SHA = "7febb8f991e416ae4e8cea76b332e30c2c78c1f55f56136f730ab57d360a4faf"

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
        not t_audit.get("passed")
        or t_freeze["selected"] != t_audit["selected"]
        or t_freeze["candidate_sha256"] != PROMOTED_CANDIDATE_SHA
        or t_audit["candidate_sha256"] != PROMOTED_CANDIDATE_SHA
        or t_proto["active_sha256"] != PRIOR_DEFAULT_SHA
    ):
        raise ValueError("Route B v8 training run records inconsistent")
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
        raise ValueError("Route B v8 confirmation / zero-shot records inconsistent")

    smokes = {}
    for label, dirname, digest in SMOKE_RUNS:
        s = json.loads(verified(runs / dirname / "summary.json", digest))
        if s["model_sha256"] != PROMOTED_CANDIDATE_SHA:
            raise ValueError(f"Smoke test {label} did not run promoted Route B v8 checkpoint")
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
            "passed_formal_gate": bool(t_audit["passed"]),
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
            "description": "Residual velocity model fitted strictly on the 36 base SKUs (excluding all 8 EXTRA_STOCK transfer shapes) and paired against rb_hermite_vis_resid_v3b across 6 independent seeds (48 unseen picks per role).",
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
    assert data["selected_profile"] == "rb_turbo_v8c"
    assert data["promoted_default_sha256"] == PROMOTED_CANDIDATE_SHA
    assert data["prior_default_sha256"] == PRIOR_DEFAULT_SHA
    assert data["training_run"]["passed_formal_gate"] is True
    c_cand = data["frozen_confirmation_3_orders"]["totals"]["candidate"]
    assert c_cand["strict"] == c_cand["pieces"] == 132
    p_cand = data["pooled_6_paired_eval_orders"]["candidate"]
    p_act = data["pooled_6_paired_eval_orders"]["active"]
    assert p_cand["pieces"] == p_act["pieces"] == 264
    assert p_cand["single_lifts"] == 264 and p_cand["wrong"] == 0 and p_cand["multi_lifts"] == 0
    assert p_cand["strict"] >= 262 and p_cand["strict_per_sim_min"] > p_act["strict_per_sim_min"] * 1.09
    z_cand = data["zeroshot_unseen_8_shapes_6_orders"]["totals"]["zeroshot"]
    z_act = data["zeroshot_unseen_8_shapes_6_orders"]["totals"]["active"]
    assert z_cand["pieces"] == z_act["pieces"] == 48
    assert z_cand["strict"] == 48 and z_cand["strict_per_sim_min"] > z_act["strict_per_sim_min"] * 1.08
    for label in ("smoke_1", "smoke_2"):
        s = data["local_default_promotion"]["default_entry_smoke_tests"][label]
        assert s["single_lifts"] == s["pieces"] == 16 and s["contacts"] == 0
