"""TossingBot-style zero-mean per-row object-visual residual ballistic throw controller."""
import json
from pathlib import Path
import numpy as np

from conveyor_landing_choice import BIN_FLOOR_M
from sort_vision import BINS

TOP = 0.118  # Belt surface height in metres (matches conveyor_sorting_scene.TOP).
G = 9.81


def _row_bucket(throw_height_m):
    h = float(throw_height_m)
    return 0 if h <= 0.283 else (1 if h <= 0.296 else 2)


def _obj_features(view, z_pile_m, lane_m):
    """Build 10-dim 100% camera-only object+target feature vector (zero SKU/GT leakage)."""
    thk = max(0.008, float(view["z"]) - TOP)
    shape = [float(v) for v in view["shape"]]
    return np.array([thk, float(z_pile_m), *shape, abs(float(lane_m))], dtype=float)


def fit_residual_model(pick_files, *, lambdas=(50.0, 150.0, 400.0), exclude_skus=()):
    """Fit per-kind zero-mean per-row Ridge object-visual residual models strictly from dev picks."""
    excluded = set(exclude_skus)
    rows = []
    for path in pick_files:
        p = Path(path)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                if excluded and r.get("name") in excluded:
                    continue
                rows.append(r)

    models = {}
    for kind in ("box", "round"):
        sub = [
            r for r in rows
            if r.get("predicted") == kind
            and r.get("after_pick_bin") == kind
            and r.get("optical_shape") is not None
            and r.get("camera_top_m") is not None
            and r.get("after_pick_xyz_m") is not None
        ]
        if len(sub) < 40:
            raise ValueError(f"Insufficient dev picks for {kind}: {len(sub)}")

        # Compute per-(mode, row) mean landing Y strictly on dev so residual is zero-mean per row.
        by_rk = {}
        for r in sub:
            rk = (r.get("round_mode", "normal"), _row_bucket(r["throw_height_m"]))
            by_rk.setdefault(rk, []).append(float(r["after_pick_xyz_m"][1]))
        rk_mean = {k: float(np.mean(v)) for k, v in by_rk.items()}
        global_mean = float(np.mean([float(r["after_pick_xyz_m"][1]) for r in sub]))

        X_list, y_res_list = [], []
        for r in sub:
            sel = r.get("landing_selection") or {}
            z_pile = float(sel.get("chosen_height_m", 0.012) or 0.012)
            fake_view = {"z": r["camera_top_m"], "shape": r["optical_shape"]}
            X_list.append(_obj_features(fake_view, z_pile, r["lane_m"]))
            rk = (r.get("round_mode", "normal"), _row_bucket(r["throw_height_m"]))
            y_res_list.append(float(r["after_pick_xyz_m"][1]) - rk_mean.get(rk, global_mean))

        X = np.asarray(X_list, dtype=float)
        y_res = np.asarray(y_res_list, dtype=float)
        mu = X.mean(axis=0)
        sd = np.maximum(X.std(axis=0), 1e-6)
        Z = (X - mu) / sd
        A = np.column_stack([np.ones(len(Z)), Z])

        n = len(A)
        best_lam, best_cv = float(lambdas[0]), float("inf")
        for lam in lambdas:
            sq_err = 0.0
            reg = np.eye(A.shape[1]) * float(lam)
            reg[0, 0] = 0.0
            for fold in range(5):
                val_mask = (np.arange(n) % 5) == fold
                tr_mask = ~val_mask
                w = np.linalg.solve(A[tr_mask].T @ A[tr_mask] + reg, A[tr_mask].T @ y_res[tr_mask])
                diff = y_res[val_mask] - (A[val_mask] @ w)
                sq_err += float(np.sum(diff * diff))
            cv_rmse = float(np.sqrt(sq_err / n))
            if cv_rmse < best_cv:
                best_cv = cv_rmse
                best_lam = float(lam)

        reg = np.eye(A.shape[1]) * best_lam
        reg[0, 0] = 0.0
        w_full = np.linalg.solve(A.T @ A + reg, A.T @ y_res)
        pred_full = A @ w_full
        models[kind] = dict(
            n_train=int(n),
            ridge_lambda=float(best_lam),
            cv_rmse_mm=round(best_cv * 1000.0, 2),
            train_rmse_mm=round(float(np.sqrt(np.mean((y_res - pred_full) ** 2))) * 1000.0, 2),
            base_rmse_mm=round(float(np.std(y_res)) * 1000.0, 2),
            mu=[float(v) for v in mu],
            sd=[float(v) for v in sd],
            weights=[float(v) for v in w_full],
        )
    return models


def compute_residual_throw(view, kind, mode, lane_m, release_y_m, throw_height_m, selection, cfg):
    """Apply zero-mean visual-residual velocity compensation and thickness/lane safety guards.

    Returns (lane_m, release_y_m, throw_speed_m_s, info_dict).
    """
    sel = selection or {}
    z_pile = float(sel.get("chosen_height_m", 0.012) or 0.012)
    z_surf = BIN_FLOOR_M + z_pile
    thk = max(0.008, float(view["z"]) - TOP)

    # 1. Size/thickness-aware outer lane & front-rim release safety guards.
    adj_lane = float(lane_m)
    adj_rel_y = float(release_y_m)

    max_thick_lane = float(cfg.get("max_thick_box_lane_m", 0.038))
    if kind == "box" and mode == "thick_box" and abs(adj_lane) > max_thick_lane:
        adj_lane = float(np.sign(adj_lane) * max_thick_lane)
    max_normal_box_lane = cfg.get("max_normal_box_lane_m")
    if kind == "box" and mode != "thick_box" and max_normal_box_lane is not None and abs(adj_lane) > float(max_normal_box_lane):
        adj_lane = float(np.sign(adj_lane) * float(max_normal_box_lane))

    # Preserve proven Row-2 reach boost while guaranteeing release_outside_front_rim=True.
    applied_row2_boost = 0.0
    if throw_height_m >= 0.300:
        if kind == "round":
            applied_row2_boost = float(cfg.get("row2_round_boost_m", 0.0))
        elif mode == "thick_box" and "row2_thick_box_boost_m" in cfg:
            applied_row2_boost = float(cfg["row2_thick_box_boost_m"])
        else:
            applied_row2_boost = float(cfg.get("row2_box_boost_m", 0.0))
        adj_rel_y += applied_row2_boost
    front_rim_y = BINS[kind][1] - (0.095 if kind == "round" else 0.092)
    rim_margin = float(cfg.get(f"rim_margin_{kind}_m", 0.024)) + float(cfg.get("rim_thk_slope", 0.25)) * max(0.0, thk - 0.022)
    adj_rel_y = float(min(adj_rel_y, front_rim_y - rim_margin))

    # 2. Analytic ballistic flight time t_f and zero-mean visual residual prediction.
    drop = max(0.05, float(throw_height_m) - z_surf - 0.5 * thk)
    t_f = float(np.sqrt(2.0 * drop / G))
    kind_model = cfg["models"][kind]
    phi = _obj_features(view, z_pile, adj_lane)
    mu = np.asarray(kind_model["mu"], dtype=float)
    sd = np.asarray(kind_model["sd"], dtype=float)
    w = np.asarray(kind_model["weights"], dtype=float)
    z_vec = np.clip((phi - mu) / sd, -3.0, 3.0)
    # Predicted deviation of this object relative to its row mean (metres):
    # positive => this object tends to land long -> reduce v_cmd; negative => lands short -> boost v_cmd.
    pred_delta_y = float(w[0] + np.dot(w[1:], z_vec))

    gain = float(cfg.get(f"residual_gain_{kind}", cfg.get("residual_gain", 0.40)))
    v_base = float(cfg.get(f"v_base_{kind}_m_s", 0.642 if kind == "box" else 0.650))
    dv = -gain * (pred_delta_y / max(0.12, t_f))
    # Row-aware asymmetric risk bounds: prevent braking into front rim on Row 0/1 or boosting over back wall on Row 2.
    row_id = _row_bucket(throw_height_m)
    dv_clip = float(cfg.get(f"max_dv_{kind}_m_s", cfg.get("max_dv_m_s", 0.036)))
    dv_lo = float(cfg.get(f"dv_min_row{row_id}_{kind}_m_s", cfg.get(f"dv_min_row{row_id}_m_s", -dv_clip)))
    dv_hi = float(cfg.get(f"dv_max_row{row_id}_{kind}_m_s", cfg.get(f"dv_max_row{row_id}_m_s", dv_clip)))
    dv = float(np.clip(dv, max(-dv_clip, dv_lo), min(dv_clip, dv_hi)))
    # Compensate slightly when rim safety guard pulls back a Row-2 thick box release point.
    if row_id == 2 and kind == "box" and adj_rel_y < release_y_m + applied_row2_boost - 1e-4:
        pulled_m = (release_y_m + applied_row2_boost) - adj_rel_y
        dv += min(0.022, 0.85 * pulled_m / max(0.14, t_f))
    v_cmd = float(v_base + dv)

    return adj_lane, adj_rel_y, v_cmd, dict(
        pred_delta_y_mm=round(pred_delta_y * 1000.0, 2),
        t_flight_s=round(t_f, 4),
        dv_m_s=round(dv, 4),
        v_cmd_m_s=round(v_cmd, 4),
        adj_rel_y_m=round(adj_rel_y, 4),
        adj_lane_m=round(adj_lane, 4),
    )
