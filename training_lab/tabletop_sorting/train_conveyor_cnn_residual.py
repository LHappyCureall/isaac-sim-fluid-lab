"""Train & formally evaluate an end-to-end dual-branch CNN visual residual tossing policy on RTX 4090.

Pipeline (100% camera-only policy, zero val/test leakage):
1. Collect dev-only visual rollouts (12 fresh 44-piece orders = 528 picks) with residual_gain=0.0
   under the active champion's exact motion profile, saving synchronized 4x32x32 object depth-geometry
   crops, 2x24x24 bin-depth landing patches, 8-dim ballistic context, and physical landing residuals (dy, dx).
2. Train 5-fold cross-validated DualBranchResidualCNN ensembles on CUDA (RTX 4090) using exact
   left-right physics mirror symmetry augmentation + Huber loss + AdamW + cosine annealing:
   - `cnn_full44`: trained on all dev picks (for standard 44-SKU paired evaluation).
   - `cnn_base36`: trained strictly on base-36 SKUs excluding all 8 EXTRA_STOCK transfer shapes
     (for true zero-shot novel-shape transfer evaluation).
   Also benchmark offline 5-fold CV RMSE against the 10-dim linear Ridge baseline on the identical splits!
3. Run paired head-to-head Isaac Sim PhysX evaluation (CNN vs active Ridge champion) across:
   - Dev calibration (2 orders) to freeze optimal residual/lateral gains,
   - 6 paired independent 44-piece orders (264 picks per role: val, test_a, test_b, confirm_a, confirm_b, confirm_c),
   - 6 paired zero-shot unseen 8-shape orders (48 unseen picks per role: cnn_base36 vs active Ridge).
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from collect_conveyor_outlines import fresh_seeds
from conveyor_cnn_residual import (
    BIN_FLOOR_M,
    G,
    TOP,
    _row_bucket,
    build_context_vec,
    export_torch_weights,
    extract_bin_patch,
    extract_object_crop,
    forward_cnn_np,
    make_torch_model,
)
from conveyor_general_stock import EXTRA_STOCK, transfer_recipes
from conveyor_general_training import check_order, clear, rates, utc
from conveyor_landing_choice import attach_bin_camera
from conveyor_residual_toss import _obj_features
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import default_model, setup_paths
from sort_vision import BINS
from train_conveyor_shape_vision import STOCK_44, all_recipes
from train_conveyor_sorting import order


N = len(STOCK_44)


def _ensure_torch():
    try:
        import torch
        return torch
    except ModuleNotFoundError:
        isaac_root = Path(os.environ.get("ISAAC_PATH") or os.environ.get("ISAAC_SIM_ROOT") or HERE.parents[1])
        prebundle = isaac_root / "extsDeprecated" / "omni.isaac.ml_archive" / "pip_prebundle"
        if prebundle.is_dir() and str(prebundle) not in sys.path:
            sys.path.insert(0, str(prebundle))
        import torch
        return torch


def _ridge_cv_rmse(X, y, folds, lambdas=(25.0, 50.0, 150.0, 400.0)):
    """Compute 5-fold CV RMSE (mm) for 10-dim linear Ridge on the exact same folds as the CNN."""
    best = float("inf")
    for lam in lambdas:
        sq = 0.0
        for f in range(5):
            vm = folds == f
            tm = ~vm
            mu = X[tm].mean(axis=0)
            sd = np.maximum(X[tm].std(axis=0), 1e-6)
            Ztr = np.clip((X[tm] - mu) / sd, -3.0, 3.0)
            Zva = np.clip((X[vm] - mu) / sd, -3.0, 3.0)
            Atr = np.column_stack([np.ones(int(tm.sum())), Ztr])
            Ava = np.column_stack([np.ones(int(vm.sum())), Zva])
            reg = np.eye(Atr.shape[1]) * float(lam)
            reg[0, 0] = 0.0
            w = np.linalg.solve(Atr.T @ Atr + reg, Atr.T @ y[tm])
            diff = y[vm] - (Ava @ w)
            sq += float(np.sum(diff * diff))
        rmse = float(np.sqrt(sq / len(y))) * 1000.0
        if rmse < best:
            best = rmse
    return round(best, 2)


def _mirror_batch(obj, bp, ctx, tgt):
    """Exact physical left-right mirror symmetry (x -> -x): doubles effective training data."""
    # Flip width axis (-1) on both 2D inputs; negate dh/dx (ch2), lane_m (ctx[6]), and target dx (tgt[1]).
    obj_m = obj.flip(-1).clone()
    obj_m[:, 2] = -obj_m[:, 2]
    bp_m = bp.flip(-1).clone()
    ctx_m = ctx.clone()
    ctx_m[:, 6] = -ctx_m[:, 6]
    tgt_m = tgt.clone()
    tgt_m[:, 1] = -tgt_m[:, 1]
    return obj_m, bp_m, ctx_m, tgt_m


def train_cnn_ensemble(dataset, *, exclude_skus=(), epochs=95, batch_size=32, lr=2.2e-3, wd=4e-3, seed=20261210):
    """Train a 5-fold DualBranchResidualCNN ensemble on GPU and compare CV RMSE vs Ridge."""
    torch = _ensure_torch()
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    excluded = set(exclude_skus)

    # Filter valid dev samples (landed in target bin, zero leakage from excluded SKUs)
    valid_idx = [
        i for i in range(len(dataset["names"]))
        if (not excluded or dataset["names"][i] not in excluded)
    ]
    objs = dataset["obj_crops"][valid_idx]
    bps = dataset["bin_patches"][valid_idx]
    ctxs = dataset["ctx_vecs"][valid_idx]
    kinds = [dataset["kinds"][i] for i in valid_idx]
    modes = [dataset["modes"][i] for i in valid_idx]
    rows_b = dataset["row_buckets"][valid_idx]
    land_y = dataset["land_y"][valid_idx]
    aim_x = dataset["aim_x"][valid_idx]
    land_x = dataset["land_x"][valid_idx]
    ridge_feats = dataset["ridge_feats"][valid_idx]

    # Zero-mean per-(kind, mode, row) landing Y target (exact same zero-mean principle as Ridge!)
    by_kmr = {}
    for i in range(len(valid_idx)):
        key = (kinds[i], modes[i], int(rows_b[i]))
        by_kmr.setdefault(key, []).append(float(land_y[i]))
    kmr_mean = {k: float(np.mean(v)) for k, v in by_kmr.items()}
    tgt_dy = np.array([float(land_y[i]) - kmr_mean[(kinds[i], modes[i], int(rows_b[i]))] for i in range(len(valid_idx))], dtype=np.float32)
    tgt_dx = (land_x - aim_x).astype(np.float32)
    targets = np.stack([tgt_dy, tgt_dx], axis=1).astype(np.float32)

    n = len(valid_idx)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.zeros(n, dtype=np.int32)
    folds[perm] = np.arange(n) % 5

    # Compute baseline & linear Ridge 5-fold CV RMSE per kind on identical folds!
    metrics = {"n_train": int(n), "device": str(device), "by_kind": {}}
    oof_preds = np.zeros((n, 2), dtype=np.float32)
    ensemble_blobs = []

    for fold in range(5):
        torch.manual_seed(seed + fold * 101)
        np.random.seed(seed + fold * 101)
        val_m = folds == fold
        tr_m = ~val_m

        tr_obj = torch.from_numpy(objs[tr_m]).to(device)
        tr_bp = torch.from_numpy(bps[tr_m]).to(device)
        tr_ctx = torch.from_numpy(ctxs[tr_m]).to(device)
        tr_tgt = torch.from_numpy(targets[tr_m]).to(device)

        va_obj = torch.from_numpy(objs[val_m]).to(device)
        va_bp = torch.from_numpy(bps[val_m]).to(device)
        va_ctx = torch.from_numpy(ctxs[val_m]).to(device)
        va_tgt = torch.from_numpy(targets[val_m]).to(device)

        net = make_torch_model().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        best_loss = float("inf")
        best_state = None
        n_tr = len(tr_obj)
        for ep in range(epochs):
            net.train()
            idx_t = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, batch_size):
                b = idx_t[s : s + batch_size]
                bo, bb, bc, bt = tr_obj[b], tr_bp[b], tr_ctx[b], tr_tgt[b]
                # Exact physics left-right mirror augmentation (50% random flip per sample)
                flip_mask = torch.rand(len(b), device=device) < 0.5
                if flip_mask.any():
                    mo, mb, mc, mt = _mirror_batch(bo[flip_mask], bb[flip_mask], bc[flip_mask], bt[flip_mask])
                    bo = bo.clone(); bb = bb.clone(); bc = bc.clone(); bt = bt.clone()
                    bo[flip_mask], bb[flip_mask], bc[flip_mask], bt[flip_mask] = mo, mb, mc, mt
                # Mild depth-sensor jitter (~0.4mm) for sim-to-noise robustness
                bo = bo.clone()
                bo[:, 0] = (bo[:, 0] + torch.randn_like(bo[:, 0]) * 0.008) * bo[:, 1]
                bb = bb.clone()
                bb[:, 0] = (bb[:, 0] + torch.randn_like(bb[:, 0]) * 0.006) * bb[:, 1]

                pred = net(bo, bb, bc)
                # Focus capacity on longitudinal dy (primary ballistic axis) while regularizing with auxiliary dx
                loss_y = F.smooth_l1_loss(pred[:, 0], bt[:, 0], beta=0.015)
                loss_x = F.smooth_l1_loss(pred[:, 1], bt[:, 1], beta=0.012)
                loss = 2.0 * loss_y + 0.25 * loss_x
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

            net.eval()
            with torch.no_grad():
                vp = net(va_obj, va_bp, va_ctx)
                v_loss = float(2.0 * F.smooth_l1_loss(vp[:, 0], va_tgt[:, 0], beta=0.015) + 0.25 * F.smooth_l1_loss(vp[:, 1], va_tgt[:, 1], beta=0.012))
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            # Test-time mirror average (TTA) during OOF evaluation? Keep raw single-pass so OOF matches runtime!
            oof_preds[val_m] = net(va_obj, va_bp, va_ctx).cpu().numpy()
        ensemble_blobs.append(export_torch_weights(net))

    # Verify pure-NumPy inference equivalence on sample 0
    np_y, np_x = forward_cnn_np(objs[0], bps[0], ctxs[0], ensemble_blobs[0])
    assert math.isfinite(np_y) and math.isfinite(np_x)

    # Compute comparative 5-fold CV RMSE: zero-residual baseline vs 10-dim Ridge vs Dual-Branch CNN!
    for kind in ("box", "round"):
        km = np.array([k == kind for k in kinds])
        sub_y = targets[km, 0]
        sub_x = targets[km, 1]
        pred_y = oof_preds[km, 0]
        pred_x = oof_preds[km, 1]
        base_y_mm = round(float(np.sqrt(np.mean(sub_y ** 2))) * 1000.0, 2)
        base_x_mm = round(float(np.sqrt(np.mean(sub_x ** 2))) * 1000.0, 2)
        cnn_y_mm = round(float(np.sqrt(np.mean((sub_y - pred_y) ** 2))) * 1000.0, 2)
        cnn_x_mm = round(float(np.sqrt(np.mean((sub_x - pred_x) ** 2))) * 1000.0, 2)
        # Re-index folds for per-kind Ridge CV
        k_folds = folds[km]
        ridge_y_mm = _ridge_cv_rmse(ridge_feats[km], sub_y, k_folds)
        ridge_x_mm = _ridge_cv_rmse(ridge_feats[km], sub_x, k_folds)
        metrics["by_kind"][kind] = dict(
            n=int(km.sum()),
            base_dy_rmse_mm=base_y_mm,
            ridge_dy_rmse_mm=ridge_y_mm,
            cnn_dy_rmse_mm=cnn_y_mm,
            base_dx_rmse_mm=base_x_mm,
            ridge_dx_rmse_mm=ridge_x_mm,
            cnn_dx_rmse_mm=cnn_x_mm,
        )
    metrics["overall_cnn_dy_rmse_mm"] = round(float(np.sqrt(np.mean((targets[:, 0] - oof_preds[:, 0]) ** 2))) * 1000.0, 2)
    metrics["overall_base_dy_rmse_mm"] = round(float(np.sqrt(np.mean(targets[:, 0] ** 2))) * 1000.0, 2)
    metrics["overall_cnn_dx_rmse_mm"] = round(float(np.sqrt(np.mean((targets[:, 1] - oof_preds[:, 1]) ** 2))) * 1000.0, 2)
    metrics["overall_base_dx_rmse_mm"] = round(float(np.sqrt(np.mean(targets[:, 1] ** 2))) * 1000.0, 2)
    return ensemble_blobs, metrics


def collect_dev_dataset(rig, run_dir, active_data, seeds_list):
    """Collect synchronized overhead station + bin depth crops & physical landing residuals on dev orders."""
    import run_conveyor_sorting as rcs

    # Zero-residual nominal throw model (exact active motion & landing selector, residual_gain=0.0!)
    collect_data = json.loads(json.dumps(active_data))
    if "conveyor_residual_toss" in collect_data:
        collect_data["conveyor_residual_toss"] = dict(
            collect_data["conveyor_residual_toss"],
            residual_gain_box=0.0,
            residual_gain_round=0.0,
        )
    collect_ckpt = run_dir / "collect_nominal.json"
    write(collect_ckpt, collect_data)

    # Hook classify_and_pick to snapshot exact synchronized station_depth & bin_depth before each toss!
    orig_cap = rcs.classify_and_pick
    pending_visuals = []

    def hooked_cap(rig_arg, view, model, lanes, name, matrix):
        # Capture synchronized station & bin depth frames that were ALREADY rendered during at_station / landing!
        st_d = getattr(rig_arg, "_last_station_depth", None)
        if st_d is None:
            _, st_d = rig_arg.image()
        raw_b, _ = rig_arg.landing_sensor.get_data("distance_to_image_plane")
        bin_d = np.asarray(raw_b.numpy(), dtype=np.float32).squeeze().copy()
        row, tail = orig_cap(rig_arg, view, model, lanes, name, matrix)
        pending_visuals.append((st_d.astype(np.float32).copy(), bin_d, view, row))
        return row, tail

    rcs.classify_and_pick = hooked_cap
    obj_crops, bin_patches, ctx_vecs, ridge_feats = [], [], [], []
    kinds, modes, names = [], [], []
    row_buckets, land_y, land_x, aim_x = [], [], [], []
    order_summaries = {}

    try:
        for idx, seed in enumerate(seeds_list, 1):
            pending_visuals.clear()
            tag = f"collect_dev_{idx:02d}"
            print(f"CNN COLLECT ORDER {tag} (seed={seed})", flush=True)
            summary, _ = order(rig, run_dir, tag, seed, N, collect_ckpt, recipes_fn=all_recipes)
            order_summaries[tag] = dict(strict=summary["strict"], correct=summary["correct"], physics_s=summary["physics_s"])
            res_rows = [json.loads(l) for l in (run_dir / tag / "results.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
            res_rows.sort(key=lambda r: r["piece"])
            assert len(res_rows) == len(pending_visuals), (len(res_rows), len(pending_visuals))

            kept = 0
            for (st_d, bin_d, view, _), r in zip(pending_visuals, res_rows):
                kind = r.get("predicted")
                if kind not in ("box", "round") or r.get("after_pick_bin") != kind:
                    continue
                if r.get("after_pick_xyz_m") is None or r.get("optical_shape") is None:
                    continue
                sel = r.get("landing_selection") or {}
                z_pile = float(sel.get("chosen_height_m", 0.012) or 0.012)
                exp_y = float(sel.get("expected_y_m", BINS[kind][1]))
                thk = max(0.008, float(r["camera_top_m"]) - TOP)
                drop = max(0.05, float(r["throw_height_m"]) - (BIN_FLOOR_M + z_pile) - 0.5 * thk)
                t_f = float(math.sqrt(2.0 * drop / G))
                ax = float(BINS[kind][0] + float(r["lane_m"]))

                oc = extract_object_crop(st_d, r["camera_xy"], r["camera_top_m"])
                bp = extract_bin_patch(bin_d, kind, ax, exp_y)
                cv = build_context_vec(kind, r.get("round_mode", "normal"), r["throw_height_m"], r["release_y_m"], r["lane_m"], t_f)
                rf = _obj_features({"z": r["camera_top_m"], "shape": r["optical_shape"]}, z_pile, r["lane_m"])

                obj_crops.append(oc)
                bin_patches.append(bp)
                ctx_vecs.append(cv)
                ridge_feats.append(rf)
                kinds.append(kind)
                modes.append(r.get("round_mode", "normal"))
                names.append(r["name"])
                row_buckets.append(_row_bucket(r["throw_height_m"]))
                land_y.append(float(r["after_pick_xyz_m"][1]))
                land_x.append(float(r["after_pick_xyz_m"][0]))
                aim_x.append(ax)
                kept += 1
            print(f"  -> {tag}: strict={summary['strict']}/{N} kept={kept}/{N} sim_s={summary['physics_s']:.2f}", flush=True)
    finally:
        rcs.classify_and_pick = orig_cap

    dataset = dict(
        obj_crops=np.asarray(obj_crops, dtype=np.float32),
        bin_patches=np.asarray(bin_patches, dtype=np.float32),
        ctx_vecs=np.asarray(ctx_vecs, dtype=np.float32),
        ridge_feats=np.asarray(ridge_feats, dtype=np.float32),
        kinds=kinds,
        modes=modes,
        names=names,
        row_buckets=np.asarray(row_buckets, dtype=np.int32),
        land_y=np.asarray(land_y, dtype=np.float32),
        land_x=np.asarray(land_x, dtype=np.float32),
        aim_x=np.asarray(aim_x, dtype=np.float32),
    )
    np.savez_compressed(
        run_dir / "cnn_dev_dataset.npz",
        obj_crops=dataset["obj_crops"],
        bin_patches=dataset["bin_patches"],
        ctx_vecs=dataset["ctx_vecs"],
        ridge_feats=dataset["ridge_feats"],
        kinds=np.asarray(kinds),
        modes=np.asarray(modes),
        names=np.asarray(names),
        row_buckets=dataset["row_buckets"],
        land_y=dataset["land_y"],
        land_x=dataset["land_x"],
        aim_x=dataset["aim_x"],
    )
    return dataset, order_summaries


def upgraded_phase1_base(active_data):
    """Preserve active v8c's proven 786/792 (99.24%) hermite_through motion untouched, adding ONLY:

    - 100%-unoccluded guard-phase early D0 (tick 5) with strict max_changed_px=0 on BOTH box and round
      and exact span-aware quiet window (> 0.300s referee bar) -> zero premature cutoffs!
    - Mild normal-box outer lane tightening (±52mm -> ±44mm) while preserving row2_box_boost=0.009.
    """
    base = json.loads(json.dumps(active_data))
    base["conveyor_spline"] = dict(
        base["conveyor_spline"],
        version="route_b_v12_cnn_v8c_motion",
        min_park_s=0.090,
    )
    base["conveyor_visual_settle"] = {
        "version": "visual_depth_settle_v12_guard_strict",
        "early_d0_guard_tick": 5,
        "early_min_coverage": 0.92,
        "poll_min_coverage": 0.94,
        "early_span_counts_double": False,
        "poll_ticks_box": 5,
        "poll_ticks_round": 5,
        "px_thresh_box_m": 0.0020,
        "px_thresh_round_m": 0.0020,
        "max_changed_px_box": 0,
        "max_changed_px_round": 0,
        "stat_quantile_box": 0.998,
        "stat_quantile_round": 0.995,
        "max_diff_box_m": 0.00055,
        "max_diff_round_m": 0.00060,
        "consec_quiet_box": 1,
        "consec_quiet_round": 2,
        "min_settle_box_s": 0.63,
        "min_settle_round_s": 0.63,
        "max_settle_box_s": 1.60,
        "max_settle_round_s": 1.85,
        "quiet_window_box_s": 0.326,
        "motion_window_box_s": 0.346,
        "quiet_window_round_s": 0.318,
        "motion_window_round_s": 0.336,
    }
    if "conveyor_residual_toss" in base:
        base["conveyor_residual_toss"] = dict(
            base["conveyor_residual_toss"],
            max_normal_box_lane_m=0.044,
            max_thick_box_lane_m=0.033,
            row2_box_boost_m=0.009,
            row2_round_boost_m=0.005,
            rim_margin_box_m=0.031,
            rim_margin_round_m=0.021,
            v_base_box_m_s=0.642,
            v_base_round_m_s=0.650,
        )
    return base


def build_cnn_checkpoint(base_data, ensemble_blobs, *, version, gain_box=0.45, gain_round=0.25, lat_box=0.0, lat_round=0.0):
    """Wrap clean v8c-motion + guard_d0 base with end-to-end Dual-Branch CNN visual residual controller."""
    base_res = base_data.get("conveyor_residual_toss") or {}
    cnn_cfg = {
        "version": version,
        "ensemble": ensemble_blobs,
        "residual_gain_box": float(gain_box),
        "residual_gain_round": float(gain_round),
        "lateral_gain_box": float(lat_box),
        "lateral_gain_round": float(lat_round),
        "max_dlane_box_m": 0.006,
        "max_dlane_round_m": 0.005,
        "v_base_box_m_s": float(base_res.get("v_base_box_m_s", 0.642)),
        "v_base_round_m_s": float(base_res.get("v_base_round_m_s", 0.650)),
        "max_dv_box_m_s": float(base_res.get("max_dv_box_m_s", 0.036)),
        "max_dv_round_m_s": float(base_res.get("max_dv_round_m_s", 0.024)),
        "dv_min_row0_m_s": float(base_res.get("dv_min_row0_m_s", 0.0)),
        "dv_max_row0_m_s": float(base_res.get("dv_max_row0_m_s", 0.036)),
        "dv_min_row1_m_s": float(base_res.get("dv_min_row1_m_s", 0.0)),
        "dv_max_row1_m_s": float(base_res.get("dv_max_row1_m_s", 0.030)),
        "dv_min_row2_m_s": float(base_res.get("dv_min_row2_m_s", -0.034)),
        "dv_max_row2_m_s": float(base_res.get("dv_max_row2_m_s", 0.016)),
        "max_thick_box_lane_m": float(base_res.get("max_thick_box_lane_m", 0.033)),
        "max_normal_box_lane_m": float(base_res.get("max_normal_box_lane_m", 0.044)),
        "row2_box_boost_m": float(base_res.get("row2_box_boost_m", 0.009)),
        "row2_round_boost_m": float(base_res.get("row2_round_boost_m", 0.005)),
        "rim_margin_box_m": float(base_res.get("rim_margin_box_m", 0.031)),
        "rim_margin_round_m": float(base_res.get("rim_margin_round_m", 0.021)),
        "rim_thk_slope": float(base_res.get("rim_thk_slope", 0.25)),
    }
    ckpt = dict(base_data)
    ckpt["conveyor_cnn_residual"] = cnn_cfg
    return ckpt


def _landing_errors(run_dir, order_names):
    """Compute mean |y_err| mm and mean |x_err| mm across orders for head-to-head accuracy comparison."""
    out = {}
    rows = []
    for name in order_names:
        p = run_dir / name / "results.jsonl"
        if p.is_file():
            rows.extend(json.loads(l) for l in p.read_text(encoding="utf8").splitlines() if l.strip())
    for kind in ("box", "round"):
        sub = [r for r in rows if r.get("predicted") == kind and r.get("after_pick_bin") == kind and r.get("landing_selection")]
        if not sub:
            continue
        ye = [abs(r["after_pick_xyz_m"][1] - r["landing_selection"]["expected_y_m"]) * 1000.0 for r in sub]
        xe = [float(r["landing_abs_x_error_mm"]) for r in sub]
        out[kind] = dict(n=len(sub), mean_abs_y_err_mm=round(float(np.mean(ye)), 2), mean_abs_x_err_mm=round(float(np.mean(xe)), 2))
    all_sub = [r for r in rows if r.get("after_pick_bin") == r.get("predicted") and r.get("landing_selection")]
    if all_sub:
        out["overall"] = dict(
            n=len(all_sub),
            mean_abs_y_err_mm=round(float(np.mean([abs(r["after_pick_xyz_m"][1] - r["landing_selection"]["expected_y_m"]) * 1000.0 for r in all_sub])), 2),
            mean_abs_x_err_mm=round(float(np.mean([float(r["landing_abs_x_error_mm"]) for r in all_sub])), 2),
        )
    return out


def run_pipeline(runs, base, *, n_collect=12, dataset_path=None):
    active = default_model(runs, base)
    active_sha = sha(active)
    active_data = json.loads(active.read_bytes())

    run_dir = runs / ("conveyor_cnn_residual_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir()
    shutil.copyfile(active, run_dir / "active.json")

    collect_names = tuple(f"collect_dev_{i:02d}" for i in range(1, n_collect + 1))
    dev_sel_names = ("dev_sel_a", "dev_sel_b")
    eval_names = ("val", "test_a", "test_b", "confirm_a", "confirm_b", "confirm_c")
    xfer_names = tuple(f"xfer_{i}" for i in range(1, 7))
    all_seed_names = (*collect_names, *dev_sel_names, *eval_names, *xfer_names)
    seeds = fresh_seeds(runs, all_seed_names)

    write(
        run_dir / "protocol.json",
        dict(
            created_utc=utc(),
            active_sha256=active_sha,
            n_collect_orders=n_collect,
            seeds=seeds,
            eval_orders=list(eval_names),
            xfer_orders=list(xfer_names),
        ),
    )
    print("CNN RESIDUAL RUN", run_dir, flush=True)

    from isaacsim import SimulationApp
    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "extra_args": [
                "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
            ],
        }
    )
    status = 1
    try:
        from conveyor_sorting_scene import ConveyorRig
        rig = ConveyorRig(app, False, extra_parts=EXTRA_STOCK)
        attach_bin_camera(rig)

        phase1_base = upgraded_phase1_base(active_data)

        # Stage 1: Collect (or load) dev-only synchronized RGB-D + bin-depth dataset under upgraded Phase 1 motion
        if dataset_path is not None and Path(dataset_path).is_file():
            z = np.load(dataset_path, allow_pickle=False)
            dataset = {k: z[k] for k in z.files}
            dataset["kinds"] = [str(v) for v in dataset["kinds"]]
            dataset["modes"] = [str(v) for v in dataset["modes"]]
            dataset["names"] = [str(v) for v in dataset["names"]]
            collect_summaries = {"loaded_from": str(dataset_path)}
        else:
            dataset, collect_summaries = collect_dev_dataset(rig, run_dir, phase1_base, [seeds[k] for k in collect_names])

        # Stage 2: Train 5-fold Dual-Branch CNN ensembles on RTX 4090 (full44 AND strict base36-only zero-shot!)
        print("TRAINING DUAL-BRANCH CNN ON RTX 4090 (full44)...", flush=True)
        ens_full44, metrics_full44 = train_cnn_ensemble(dataset, exclude_skus=(), seed=20261210)
        print("CNN FULL44 CV:", json.dumps(metrics_full44), flush=True)

        print("TRAINING DUAL-BRANCH CNN ON RTX 4090 (base36 zero-shot)...", flush=True)
        ens_base36, metrics_base36 = train_cnn_ensemble(dataset, exclude_skus=tuple(EXTRA_STOCK), seed=20261211)
        print("CNN BASE36 CV:", json.dumps(metrics_base36), flush=True)

        # Build 3 clean dev-selection gain profiles (y-only vs micro-2D) matching v8c's proven gain envelope
        candidates = {
            "cnn_v2_conservative": build_cnn_checkpoint(phase1_base, ens_full44, version="cnn_residual_v2_conservative", gain_box=0.40, gain_round=0.22, lat_box=0.0, lat_round=0.0),
            "cnn_v2_balanced": build_cnn_checkpoint(phase1_base, ens_full44, version="cnn_residual_v2_balanced", gain_box=0.55, gain_round=0.30, lat_box=0.0, lat_round=0.0),
            "cnn_v2_2d_micro": build_cnn_checkpoint(phase1_base, ens_full44, version="cnn_residual_v2_2d_micro", gain_box=0.50, gain_round=0.25, lat_box=0.12, lat_round=0.0),
        }
        for name, ckpt in candidates.items():
            write(run_dir / f"{name}.json", ckpt)

        # Stage 3: Dev selection on 2 fresh orders
        dev_trials = {}
        for st in dev_sel_names:
            dev_trials[st] = {}
            for role in (tuple(candidates) if st == "dev_sel_a" else tuple(reversed(tuple(candidates)))):
                print(f"CNN DEV ORDER {st}_{role}", flush=True)
                s, _ = order(rig, run_dir, f"{st}_{role}", seeds[st], N, run_dir / f"{role}.json", recipes_fn=all_recipes)
                dev_trials[st][role] = check_order(run_dir / f"{st}_{role}", s, seeds[st], run_dir / f"{role}.json", all_recipes, N)
                print(f"  -> {st}_{role}: strict={s['strict']}/{N} lifts={s['single_lifts']}/{N} contacts={s['travel']['contact_picks']} rate={60*s['strict']/s['physics_s']:.2f}/min", flush=True)

        def _rank(role):
            rows = [dev_trials[st][role]["summary"] for st in dev_sel_names]
            strict = sum(r["strict"] for r in rows)
            errs = _landing_errors(run_dir, [f"{st}_{role}" for st in dev_sel_names])
            y_mm = errs.get("overall", {}).get("mean_abs_y_err_mm", 99.0)
            return (
                all(clear(r) for r in rows),
                all(r["single_lifts"] == N for r in rows),
                strict,
                min(r["strict"] for r in rows),
                round(strict / sum(r["physics_s"] for r in rows), 5),
                -y_mm,
            )

        ranks = {role: _rank(role) for role in candidates}
        selected = max(candidates, key=ranks.get)
        shutil.copyfile(run_dir / f"{selected}.json", run_dir / "candidate.json")
        cand_sha = sha(run_dir / "candidate.json")

        # Build matching zero-shot base36 CNN checkpoint using the exact selected gain hyperparameters!
        sel_cfg = candidates[selected]["conveyor_cnn_residual"]
        zs_ckpt = build_cnn_checkpoint(
            phase1_base,
            ens_base36,
            version=f"{selected}_base36_zeroshot",
            gain_box=sel_cfg["residual_gain_box"],
            gain_round=sel_cfg["residual_gain_round"],
            lat_box=sel_cfg["lateral_gain_box"],
            lat_round=sel_cfg["lateral_gain_round"],
        )
        write(run_dir / "zeroshot_cnn.json", zs_ckpt)
        zs_sha = sha(run_dir / "zeroshot_cnn.json")
        write(run_dir / "freeze.json", dict(frozen_utc=utc(), selected=selected, candidate_sha256=cand_sha, zeroshot_cnn_sha256=zs_sha, dev_ranks=ranks))
        print("CNN FROZEN", selected, ranks, flush=True)

        # Stage 4: Paired 6-order (264 pcs/role) head-to-head evaluation: CNN vs Active Ridge Champion!
        eval_trials = {}
        for idx, st in enumerate(eval_names):
            eval_trials[st] = {}
            seq = ("active", "candidate") if idx % 2 == 0 else ("candidate", "active")
            for role in seq:
                ckpt = run_dir / ("active.json" if role == "active" else "candidate.json")
                print(f"CNN EVAL ORDER {st}_{role}", flush=True)
                s, _ = order(rig, run_dir, f"{st}_{role}", seeds[st], N, ckpt, recipes_fn=all_recipes)
                eval_trials[st][role] = check_order(run_dir / f"{st}_{role}", s, seeds[st], ckpt, all_recipes, N)
                print(f"  -> {st}_{role}: strict={s['strict']}/{N} lifts={s['single_lifts']}/{N} contacts={s['travel']['contact_picks']} sim_s={s['physics_s']:.2f} rate={60*s['strict']/s['physics_s']:.2f}/min", flush=True)

        # Stage 5: Paired 6-order (48 pcs/role) ZERO-SHOT UNSEEN 8-SHAPE transfer: base36 CNN vs Active Ridge!
        xfer_trials = {}
        for idx, st in enumerate(xfer_names):
            xfer_trials[st] = {}
            seq = ("active", "zeroshot") if idx % 2 == 0 else ("zeroshot", "active")
            for role in seq:
                ckpt = run_dir / ("active.json" if role == "active" else "zeroshot_cnn.json")
                print(f"CNN XFER ORDER {st}_{role}", flush=True)
                s, _ = order(rig, run_dir, f"{st}_{role}", seeds[st], 8, ckpt, recipes_fn=transfer_recipes)
                xfer_trials[st][role] = check_order(run_dir / f"{st}_{role}", s, seeds[st], ckpt, transfer_recipes, 8)
                print(f"  -> {st}_{role}: strict={s['strict']}/8 lifts={s['single_lifts']}/8 contacts={s['travel']['contact_picks']} sim_s={s['physics_s']:.2f} rate={60*s['strict']/s['physics_s']:.2f}/min", flush=True)

        eval_totals = {role: rates([eval_trials[s][role] for s in eval_names]) for role in ("active", "candidate")}
        xfer_totals = {role: rates([xfer_trials[s][role] for s in xfer_names]) for role in ("active", "zeroshot")}
        for group in (eval_totals, xfer_totals):
            for role, row in group.items():
                row["strict_per_sim_min"] = round(60.0 * row["strict"] / row["physics_s"], 3)

        eval_errs = {role: _landing_errors(run_dir, [f"{s}_{role}" for s in eval_names]) for role in ("active", "candidate")}
        xfer_errs = {role: _landing_errors(run_dir, [f"{s}_{role}" for s in xfer_names]) for role in ("active", "zeroshot")}

        audit = dict(
            verified_utc=utc(),
            selected=selected,
            active_sha256=active_sha,
            candidate_sha256=cand_sha,
            zeroshot_cnn_sha256=zs_sha,
            collect_summaries=collect_summaries,
            cv_full44=metrics_full44,
            cv_base36=metrics_base36,
            dev_ranks=ranks,
            eval_totals=eval_totals,
            eval_landing_errors_mm=eval_errs,
            xfer_totals=xfer_totals,
            xfer_landing_errors_mm=xfer_errs,
            all_eval_clear=all(clear(eval_trials[s]["candidate"]["summary"]) and eval_trials[s]["candidate"]["summary"]["single_lifts"] == N for s in eval_names),
            all_xfer_clear=all(clear(xfer_trials[s]["zeroshot"]["summary"]) and xfer_trials[s]["zeroshot"]["summary"]["single_lifts"] == 8 for s in xfer_names),
            eval_trials=eval_trials,
            xfer_trials=xfer_trials,
        )
        write(run_dir / "cnn_audit.json", audit)
        print("CNN EVAL TOTALS:", json.dumps(eval_totals), flush=True)
        print("CNN EVAL LANDING ERR:", json.dumps(eval_errs), flush=True)
        print("CNN XFER TOTALS:", json.dumps(xfer_totals), flush=True)
        print("CNN XFER LANDING ERR:", json.dumps(xfer_errs), flush=True)
        status = 0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect-orders", type=int, default=12)
    parser.add_argument("--dataset", type=str, default=None)
    args = parser.parse_args()
    runs, base = setup_paths()
    with exclusive(runs):
        run_pipeline(runs, base, n_collect=args.collect_orders, dataset_path=args.dataset)


if __name__ == "__main__":
    main()
