"""Closed-loop overhead bin-depth visual settling detector (100% camera-driven)."""
import numpy as np

from conveyor_landing_choice import BIN_FLOOR_M, CAMERA_XYZ
from conveyor_landing_2d import BOX_INTERIOR_X, BOX_INTERIOR_Y, ROUND_INTERIOR_R
from sort_vision import BINS

_DEPTH_SHAPE = (144, 240)
_V_GRID, _U_GRID = np.ogrid[: _DEPTH_SHAPE[0], : _DEPTH_SHAPE[1]]


def _bin_mask(depth, kind, aim_xy=None, roi_radius_m=None):
    cx, cy, cz = CAMERA_XYZ
    bx, by = BINS[kind]
    height, width = depth.shape
    valid = np.isfinite(depth) & (depth >= cz - 0.235) & (depth <= cz - BIN_FLOOR_M + 0.004)
    d = np.where(valid, depth, 0.0)
    x = cx + (_U_GRID + 0.5 - width / 2.0) * d / width
    y = cy - (_V_GRID + 0.5 - height / 2.0) * d / width
    if kind == "box":
        mask = valid & (np.abs(x - bx) <= BOX_INTERIOR_X) & (np.abs(y - by) <= BOX_INTERIOR_Y)
    else:
        mask = valid & (((x - bx) ** 2 + (y - by) ** 2) <= ROUND_INTERIOR_R ** 2)
    if aim_xy is not None and roi_radius_m is not None:
        ax, ay = float(aim_xy[0]), float(aim_xy[1])
        r = float(roi_radius_m)
        roi = mask & (((x - ax) ** 2 + (y - ay) ** 2) <= r * r)
        if int(roi.sum()) >= 60:
            return roi
    return mask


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


def _frame_is_quiet(
    prev_d,
    cur_d,
    kind,
    *,
    px_thresh_m,
    max_changed_px,
    max_diff_m,
    stat_quantile=None,
    aim_xy=None,
    roi_radius_m=None,
    min_coverage=0.94,
):
    """Compare two depth frames inside the target bin (or local landing ROI) interior (NaN/inf-safe)."""
    m_prev = _bin_mask(prev_d, kind, aim_xy=aim_xy, roi_radius_m=roi_radius_m)
    m_cur = _bin_mask(cur_d, kind, aim_xy=aim_xy, roi_radius_m=roi_radius_m)
    both = m_prev & m_cur
    union = m_prev | m_cur
    union_n = int(union.sum())
    if union_n == 0:
        return True, 0, 0.0, 1.0
    coverage = float(both.sum()) / float(union_n)
    # If arm/gripper occluded part of the bin/ROI in prev_d, coverage drops below min_coverage -> invalid/not quiet.
    if coverage < float(min_coverage):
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
    aim_xy=None,
):
    """Hold at standby until overhead bin depth shows the piece has come to rest.

    Supports optional mid-return / guard baseline frame (early_d0), local landing-zone
    ROI masking (roi_radius_m), and exact span-aware quiet windows (quiet_window_*_s).
    """
    from cup_scene import DT

    if getattr(rig, "landing_sensor", None) is None:
        elapsed_s = (len(rig.trace) - open_applied_index) * DT
        wait_s = max(float(min_park_s), float(fallback_target_s) - elapsed_s)
        rig._observe_next_hold = getattr(rig, "early_scan", None) is not None
        rig.move(wait_s, rig.target, 0.04)
        return dict(mode="fallback", renders=0, total_settle_s=round((len(rig.trace) - open_applied_index) * DT, 4))

    poll_ticks = int(cfg.get(f"poll_ticks_{kind}", cfg.get("poll_ticks", 6)))
    px_thresh_m = float(cfg.get(f"px_thresh_{kind}_m", cfg.get("px_thresh_m", 0.0020)))
    max_changed_px = int(cfg.get(f"max_changed_px_{kind}", cfg.get("max_changed_px", 0)))
    max_diff_m = float(cfg.get(f"max_diff_{kind}_m", cfg.get("max_diff_m", 0.0005)))
    stat_q = cfg.get(f"stat_quantile_{kind}", cfg.get("stat_quantile"))
    consec_req = int(cfg.get(f"consec_quiet_{kind}", cfg.get("consec_quiet", 1)))
    min_settle_s = float(cfg.get(f"min_settle_{kind}_s", cfg.get("min_settle_s", 0.64)))
    max_settle_s = float(cfg.get(f"max_settle_{kind}_s", cfg.get("max_settle_s", 1.42)))
    tail_quiet_s = float(cfg.get(f"tail_quiet_{kind}_s", cfg.get("tail_quiet_s", 0.23)))
    tail_after_motion_s = float(cfg.get(f"tail_motion_{kind}_s", cfg.get("tail_motion_s", 0.24)))
    quiet_window_s = cfg.get(f"quiet_window_{kind}_s", cfg.get("quiet_window_s"))
    motion_window_s = cfg.get(f"motion_window_{kind}_s", cfg.get("motion_window_s"))
    roi_radius_m = cfg.get(f"roi_radius_{kind}_m", cfg.get("roi_radius_m"))
    early_min_cov = float(cfg.get("early_min_coverage", 0.94))
    poll_min_cov = float(cfg.get("poll_min_coverage", 0.94))
    pre_delay_s = float(cfg.get("pre_delay_s", 0.0))

    if pre_delay_s > 0.0:
        rig.move(pre_delay_s, rig.target, 0.04)

    renders = 0
    quiet_streak = 0
    saw_motion = False
    quiet_detected_s = None
    first_quiet_idx = None
    used_early_d0 = False
    early_cov = None

    if early_d0 is not None:
        # Take D1 right at return arrival and immediately test against unoccluded mid-return/guard D0!
        cur_d = capture_bin_depth(rig)
        cur_idx = len(rig.trace)
        renders = 2  # early_d0 + cur_d
        is_q, _, _, cov = _frame_is_quiet(
            early_d0,
            cur_d,
            kind,
            px_thresh_m=px_thresh_m,
            max_changed_px=max_changed_px,
            max_diff_m=max_diff_m,
            stat_quantile=stat_q,
            aim_xy=aim_xy,
            roi_radius_m=roi_radius_m,
            min_coverage=early_min_cov,
        )
        early_cov = round(cov, 4)
        prev_d = cur_d
        prev_idx = cur_idx
        if cov >= early_min_cov:
            used_early_d0 = True
            if is_q:
                quiet_streak = 1
                first_quiet_idx = early_d0_index if early_d0_index is not None else prev_idx
                dt_span = (cur_idx - early_d0_index) * DT if early_d0_index is not None else 0.0
                if quiet_streak >= consec_req or (cfg.get("early_span_counts_double", False) and dt_span >= 0.085):
                    quiet_detected_s = (cur_idx - open_applied_index) * DT
            else:
                saw_motion = True
    else:
        prev_d = capture_bin_depth(rig)
        prev_idx = len(rig.trace)
        renders = 1

    while quiet_detected_s is None:
        elapsed_s = (len(rig.trace) - open_applied_index) * DT
        if elapsed_s + poll_ticks * DT + min_park_s >= max_settle_s:
            break
        rig.move(poll_ticks * DT, rig.target, 0.04)
        cur_d = capture_bin_depth(rig)
        cur_idx = len(rig.trace)
        renders += 1
        is_q, _, _, _ = _frame_is_quiet(
            prev_d,
            cur_d,
            kind,
            px_thresh_m=px_thresh_m,
            max_changed_px=max_changed_px,
            max_diff_m=max_diff_m,
            stat_quantile=stat_q,
            aim_xy=aim_xy,
            roi_radius_m=roi_radius_m,
            min_coverage=poll_min_cov,
        )
        if is_q:
            if quiet_streak == 0:
                first_quiet_idx = prev_idx
            quiet_streak += 1
            if quiet_streak >= consec_req:
                quiet_detected_s = (cur_idx - open_applied_index) * DT
                prev_d = cur_d
                prev_idx = cur_idx
                break
        else:
            saw_motion = True
            quiet_streak = 0
            first_quiet_idx = None
        prev_d = cur_d
        prev_idx = cur_idx

    elapsed_s = (len(rig.trace) - open_applied_index) * DT
    first_quiet_s = None if first_quiet_idx is None else (first_quiet_idx - open_applied_index) * DT
    if quiet_detected_s is not None:
        if quiet_window_s is not None and first_quiet_s is not None:
            win = float(motion_window_s if (saw_motion and motion_window_s is not None) else quiet_window_s)
            target_end_s = min(max_settle_s, max(min_settle_s, first_quiet_s + win))
        else:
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
        early_cov=early_cov,
        saw_motion=saw_motion,
        first_quiet_s=None if first_quiet_s is None else round(first_quiet_s, 4),
        quiet_detected_s=None if quiet_detected_s is None else round(quiet_detected_s, 4),
        total_settle_s=round(total_s, 4),
        timed_out=quiet_detected_s is None,
    )
