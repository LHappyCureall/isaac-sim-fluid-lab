"""Closed-loop overhead bin-depth visual settling detector (100% camera-driven)."""
import numpy as np

from conveyor_landing_choice import BIN_FLOOR_M, CAMERA_XYZ
from conveyor_landing_2d import BOX_INTERIOR_X, BOX_INTERIOR_Y, ROUND_INTERIOR_R
from sort_vision import BINS

_DEPTH_SHAPE = (144, 240)
_V_GRID, _U_GRID = np.ogrid[: _DEPTH_SHAPE[0], : _DEPTH_SHAPE[1]]


def _bin_mask(depth, kind):
    cx, cy, cz = CAMERA_XYZ
    bx, by = BINS[kind]
    height, width = depth.shape
    valid = np.isfinite(depth) & (depth >= cz - 0.235) & (depth <= cz - BIN_FLOOR_M + 0.004)
    d = np.where(valid, depth, 0.0)
    x = cx + (_U_GRID + 0.5 - width / 2.0) * d / width
    y = cy - (_V_GRID + 0.5 - height / 2.0) * d / width
    if kind == "box":
        return valid & (np.abs(x - bx) <= BOX_INTERIOR_X) & (np.abs(y - by) <= BOX_INTERIOR_Y)
    return valid & (((x - bx) ** 2 + (y - by) ** 2) <= ROUND_INTERIOR_R ** 2)


def capture_bin_depth(rig):
    """Trigger synchronized sensor update and return (144, 240) bin depth array."""
    rig.image()
    raw, _ = rig.landing_sensor.get_data("distance_to_image_plane")
    if raw is None:
        raise RuntimeError("Bin landing camera returned no depth frame during visual settle")
    depth = np.asarray(raw.numpy(), dtype=np.float32).squeeze().copy()
    if depth.shape != _DEPTH_SHAPE:
        raise ValueError(f"Unexpected bin depth shape: {depth.shape}")
    return depth


def _frame_is_quiet(prev_d, cur_d, kind, *, px_thresh_m, max_changed_px, max_diff_m, stat_quantile=None):
    """Compare two depth frames inside the target bin interior (NaN/inf-safe)."""
    m_prev = _bin_mask(prev_d, kind)
    m_cur = _bin_mask(cur_d, kind)
    both = m_prev & m_cur
    union = m_prev | m_cur
    union_n = int(union.sum())
    if union_n == 0:
        return True, 0, 0.0, 1.0
    coverage = float(both.sum()) / float(union_n)
    # If arm/gripper occluded part of the bin in prev_d, coverage drops below 0.94 -> treat as invalid/not quiet.
    if coverage < 0.94:
        return False, union_n, 1.0, coverage
    diff = np.abs(cur_d[both] - prev_d[both])
    changed_px = int(np.count_nonzero(diff > px_thresh_m))
    if stat_quantile is not None:
        metric = float(np.quantile(diff, float(stat_quantile)))
    else:
        metric = float(diff.max())
    return (changed_px <= max_changed_px and metric < max_diff_m), changed_px, metric, coverage


def visual_settle_hold(
    rig,
    kind,
    open_applied_index,
    cfg,
    fallback_target_s,
    min_park_s=0.14,
    *,
    early_d0=None,
    early_d0_index=None,
):
    """Hold at standby until overhead bin depth shows the piece has come to rest.

    Supports optional mid-return baseline frame (early_d0) captured once the arm clears
    the bin FOV during return, automatically verified for >=94% unoccluded bin coverage.
    """
    from cup_scene import DT

    if getattr(rig, "landing_sensor", None) is None:
        elapsed_s = (len(rig.trace) - open_applied_index) * DT
        wait_s = max(float(min_park_s), float(fallback_target_s) - elapsed_s)
        rig._observe_next_hold = getattr(rig, "early_scan", None) is not None
        rig.move(wait_s, rig.target, 0.04)
        return dict(mode="fallback", renders=0, total_settle_s=round((len(rig.trace) - open_applied_index) * DT, 4))

    poll_ticks = int(cfg.get("poll_ticks", 6))
    px_thresh_m = float(cfg.get(f"px_thresh_{kind}_m", cfg.get("px_thresh_m", 0.0020)))
    max_changed_px = int(cfg.get(f"max_changed_px_{kind}", cfg.get("max_changed_px", 0)))
    max_diff_m = float(cfg.get(f"max_diff_{kind}_m", cfg.get("max_diff_m", 0.0005)))
    stat_q = cfg.get(f"stat_quantile_{kind}", cfg.get("stat_quantile"))
    consec_req = int(cfg.get(f"consec_quiet_{kind}", cfg.get("consec_quiet", 1)))
    min_settle_s = float(cfg.get(f"min_settle_{kind}_s", cfg.get("min_settle_s", 0.64)))
    max_settle_s = float(cfg.get(f"max_settle_{kind}_s", cfg.get("max_settle_s", 1.42)))
    tail_quiet_s = float(cfg.get(f"tail_quiet_{kind}_s", cfg.get("tail_quiet_s", 0.23)))
    tail_after_motion_s = float(cfg.get(f"tail_motion_{kind}_s", cfg.get("tail_motion_s", 0.24)))
    pre_delay_s = float(cfg.get("pre_delay_s", 0.0))

    if pre_delay_s > 0.0:
        rig.move(pre_delay_s, rig.target, 0.04)

    renders = 0
    quiet_streak = 0
    saw_motion = False
    quiet_detected_s = None
    used_early_d0 = False

    if early_d0 is not None:
        # Take D1 right at return arrival and immediately test against unoccluded mid-return D0!
        cur_d = capture_bin_depth(rig)
        renders = 2  # early_d0 + cur_d
        is_q, _, _, cov = _frame_is_quiet(
            early_d0,
            cur_d,
            kind,
            px_thresh_m=px_thresh_m,
            max_changed_px=max_changed_px,
            max_diff_m=max_diff_m,
            stat_quantile=stat_q,
        )
        prev_d = cur_d
        if cov >= 0.94:
            used_early_d0 = True
            if is_q:
                quiet_streak = 1
                # If D0 -> D1 spanned >= 0.075s cleanly unoccluded and quiet, optionally count as early confirmation.
                dt_span = (len(rig.trace) - early_d0_index) * DT if early_d0_index is not None else 0.0
                if quiet_streak >= consec_req or (cfg.get("early_span_counts_double", False) and dt_span >= 0.085):
                    quiet_detected_s = (len(rig.trace) - open_applied_index) * DT
            else:
                saw_motion = True
    else:
        prev_d = capture_bin_depth(rig)
        renders = 1

    while quiet_detected_s is None:
        elapsed_s = (len(rig.trace) - open_applied_index) * DT
        if elapsed_s + poll_ticks * DT + min_park_s >= max_settle_s:
            break
        rig.move(poll_ticks * DT, rig.target, 0.04)
        cur_d = capture_bin_depth(rig)
        renders += 1
        is_q, _, _, _ = _frame_is_quiet(
            prev_d,
            cur_d,
            kind,
            px_thresh_m=px_thresh_m,
            max_changed_px=max_changed_px,
            max_diff_m=max_diff_m,
            stat_quantile=stat_q,
        )
        prev_d = cur_d
        if is_q:
            quiet_streak += 1
            if quiet_streak >= consec_req:
                quiet_detected_s = (len(rig.trace) - open_applied_index) * DT
                break
        else:
            saw_motion = True
            quiet_streak = 0

    elapsed_s = (len(rig.trace) - open_applied_index) * DT
    if quiet_detected_s is not None:
        pad = tail_after_motion_s if saw_motion else tail_quiet_s
        target_end_s = min(max_settle_s, max(min_settle_s, quiet_detected_s + pad))
    else:
        target_end_s = max_settle_s

    rem_s = max(float(min_park_s), target_end_s - elapsed_s)
    rig._observe_next_hold = getattr(rig, "early_scan", None) is not None
    rig.move(rem_s, rig.target, 0.04)
    total_s = (len(rig.trace) - open_applied_index) * DT
    return dict(
        mode="visual_depth",
        renders=renders,
        used_early_d0=used_early_d0,
        saw_motion=saw_motion,
        quiet_detected_s=None if quiet_detected_s is None else round(quiet_detected_s, 4),
        total_settle_s=round(total_s, 4),
        timed_out=quiet_detected_s is None,
    )
