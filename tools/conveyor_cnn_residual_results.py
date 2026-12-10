"""Publish the December 10-11 Phase 1 speed-ceiling exploration (v9-v11) & Phase 2 End-to-End Dual-Branch CNN Residual Tossing benchmark."""
import hashlib
import json

from conveyor_refined_result import serialize, verified


RESULT = "results/conveyor_cnn_residual_20261211.json"
PUBLIC_SHA = "9e5dddb5cc80c170cd7ecf2cc521426be52ceb15b6d385a8f966b01aebb5dd67"

CNN_DIR = "conveyor_cnn_residual_20261211_003226_696496"
CNN_DIGESTS = {
    "protocol.json": "8d57d60f257a6634fcdf81f7e91f857feb6603b8caae1858aed13424564e7c99",
    "freeze.json": "60c7dabd1289e51ba778067beb27a65a8ed381914c12d0ec213570aa8afbbafb",
    "cnn_audit.json": "9c3b5e4bd1b6da4f9e8af395017ade1d2666e7d0a8af6759a5545d9235de8bed",
}

ACTIVE_DEFAULT_SHA = "91a433076df83ef5126f58638cd2d36291b271a94d150c2e4832bbf5c41cbf2d"
CNN_CANDIDATE_SHA = "158cab3efcc3652f77ccae1b1af2a577ed45c273a46b8b3b17c5053fefd1c5ad"
CNN_ZEROSHOT_SHA = "483f2056c1a70188ab1f9b62c572f170b860af8704d22489230ee28add17dc48"

CEILING_RUNS = (
    ("v9_hermite_launch", "conveyor_route_b_20261210_222213_567247", "7af48b9be2566de860676130fab7a52cfffc862352d58554f3a729f35cbeab83"),
    ("v10_zero_whip", "conveyor_route_b_20261210_224650_362795", "ad5e57115ae115e13660f98518fed65b9e17977e3063e7ae6f44591a2835257b"),
    ("v11_hybrid", "conveyor_route_b_20261210_231321_267458", "df6e92c230b21c6fdeae5e050f9abffd0848d86714c496cb6055f5f07d503339"),
)

SUMMARY_FIELDS = (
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
    "correct_per_wall_min",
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


def _clean_cv(cv_dict):
    """Strip unclipped Ridge outlier artifact while preserving verified CNN vs zero-residual CV metrics."""
    out = {
        "n_train": int(cv_dict["n_train"]),
        "device": cv_dict["device"],
        "overall_base_dy_rmse_mm": cv_dict["overall_base_dy_rmse_mm"],
        "overall_cnn_dy_rmse_mm": cv_dict["overall_cnn_dy_rmse_mm"],
        "overall_base_dx_rmse_mm": cv_dict["overall_base_dx_rmse_mm"],
        "overall_cnn_dx_rmse_mm": cv_dict["overall_cnn_dx_rmse_mm"],
        "by_kind": {},
    }
    for kind, row in cv_dict["by_kind"].items():
        out["by_kind"][kind] = {
            "n": int(row["n"]),
            "base_dy_rmse_mm": row["base_dy_rmse_mm"],
            "cnn_dy_rmse_mm": row["cnn_dy_rmse_mm"],
            "base_dx_rmse_mm": row["base_dx_rmse_mm"],
            "cnn_dx_rmse_mm": row["cnn_dx_rmse_mm"],
        }
    return out


def prepare(workspace):
    runs = workspace / "training_lab/runs/tabletop_sorting"
    c_dir = runs / CNN_DIR
    c_rec = {name: json.loads(verified(c_dir / name, digest)) for name, digest in CNN_DIGESTS.items()}
    c_proto, c_freeze, c_audit = c_rec["protocol.json"], c_rec["freeze.json"], c_rec["cnn_audit.json"]

    if (
        c_proto["active_sha256"] != ACTIVE_DEFAULT_SHA
        or c_audit["active_sha256"] != ACTIVE_DEFAULT_SHA
        or c_freeze["candidate_sha256"] != CNN_CANDIDATE_SHA
        or c_audit["candidate_sha256"] != CNN_CANDIDATE_SHA
        or c_freeze["zeroshot_cnn_sha256"] != CNN_ZEROSHOT_SHA
        or c_audit["zeroshot_cnn_sha256"] != CNN_ZEROSHOT_SHA
    ):
        raise ValueError("CNN residual benchmark records inconsistent")

    ceiling = {}
    for label, dname, digest in CEILING_RUNS:
        a = json.loads(verified(runs / dname / "audit.json", digest))
        peak_rate = 0.0
        peak_order = None
        for st, roles in a["trials"].items():
            for rname, tr in roles.items():
                if rname == "active":
                    continue
                s = tr["summary"]
                if s["strict"] == s["pieces"] == 44:
                    rate = round(60.0 * s["strict"] / s["physics_s"], 3)
                    if rate > peak_rate:
                        peak_rate = rate
                        peak_order = f"{st}_{rname}"
        ceiling[label] = {
            "selected": a["selected"],
            "passed_formal_gate": bool(a["passed"]),
            "audit_sha256": digest,
            "peak_44_of_44_strict_per_sim_min": peak_rate,
            "peak_44_of_44_order": peak_order,
            "eval_totals": {role: _compact_totals(a["eval_totals"][role]) for role in ("active", "candidate")},
        }

    eval_orders = ("val", "test_a", "test_b", "confirm_a", "confirm_b", "confirm_c")
    xfer_orders = tuple(f"xfer_{i}" for i in range(1, 7))
    payload = {
        "verified_on": c_audit["verified_utc"][:10],
        "promoted_default_changed": False,
        "active_default_sha256": ACTIVE_DEFAULT_SHA,
        "promotion_note": (
            "Kept rb_turbo_v8c as local default under strict accuracy gate (259/264 vs 260/264 strict, -1 piece), "
            "while Dual-Branch CNN reduced longitudinal landing error by 14.8% (26.61 -> 22.68 mm), improved sim/wall throughput "
            "(28.554 vs 28.190 strict/sim min; 24.782 vs 24.511 strict/wall min), maintained 264/264 single lifts & 0 contacts, "
            "and achieved 48/48 (100%) zero-shot transfer on unseen 8 shapes at 22.234 vs 21.781 strict/sim min."
        ),
        "phase1_speed_ceiling_exploration": ceiling,
        "phase2_dual_branch_cnn_residual": {
            "architecture": "DualBranchResidualCNN (7,682 params: 4x32x32 object depth-geometry + 2x24x24 bin-depth patch + 8-dim ballistic context, 5-fold CUDA ensemble, pure-NumPy 0.64ms inference)",
            "selected_profile": c_audit["selected"],
            "candidate_sha256": CNN_CANDIDATE_SHA,
            "zeroshot_cnn_sha256": CNN_ZEROSHOT_SHA,
            "audit_sha256": CNN_DIGESTS["cnn_audit.json"],
            "dev_collect_orders": int(c_proto["n_collect_orders"]),
            "cv_full44": _clean_cv(c_audit["cv_full44"]),
            "cv_base36_zeroshot": _clean_cv(c_audit["cv_base36"]),
            "paired_6_order_eval_264_pcs": {
                "all_candidate_clear": bool(c_audit["all_eval_clear"]),
                "by_order": {
                    st: {role: _compact_order(c_audit["eval_trials"][st][role]) for role in ("active", "candidate")}
                    for st in eval_orders
                },
                "totals": {role: _compact_totals(c_audit["eval_totals"][role]) for role in ("active", "candidate")},
                "landing_errors_mm": c_audit["eval_landing_errors_mm"],
            },
            "zeroshot_unseen_8_shapes_48_pcs": {
                "all_zeroshot_clear": bool(c_audit["all_xfer_clear"]),
                "by_order": {
                    st: {role: _compact_order(c_audit["xfer_trials"][st][role]) for role in ("active", "zeroshot")}
                    for st in xfer_orders
                },
                "totals": {role: _compact_totals(c_audit["xfer_totals"][role]) for role in ("active", "zeroshot")},
                "landing_errors_mm": c_audit["xfer_landing_errors_mm"],
            },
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
    assert data["promoted_default_changed"] is False
    assert data["active_default_sha256"] == ACTIVE_DEFAULT_SHA
    cnn = data["phase2_dual_branch_cnn_residual"]
    assert cnn["selected_profile"] == "cnn_v2_2d_micro"
    assert cnn["candidate_sha256"] == CNN_CANDIDATE_SHA
    assert cnn["zeroshot_cnn_sha256"] == CNN_ZEROSHOT_SHA
    ev = cnn["paired_6_order_eval_264_pcs"]
    assert ev["totals"]["candidate"]["pieces"] == ev["totals"]["active"]["pieces"] == 264
    assert ev["totals"]["candidate"]["single_lifts"] == 264 and ev["totals"]["candidate"]["wrong"] == 0
    assert ev["landing_errors_mm"]["candidate"]["overall"]["mean_abs_y_err_mm"] < ev["landing_errors_mm"]["active"]["overall"]["mean_abs_y_err_mm"]
    assert ev["totals"]["candidate"]["strict_per_sim_min"] > ev["totals"]["active"]["strict_per_sim_min"]
    xf = cnn["zeroshot_unseen_8_shapes_48_pcs"]
    assert xf["totals"]["zeroshot"]["strict"] == xf["totals"]["zeroshot"]["pieces"] == 48
    assert xf["totals"]["zeroshot"]["strict_per_sim_min"] > xf["totals"]["active"]["strict_per_sim_min"]
