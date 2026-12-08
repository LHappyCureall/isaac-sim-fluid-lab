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


def _capture_bin_depth(rig):
    """Trigger synchronized sensor update and return (144, 240) bin depth array."""
    rig.image()
    raw, _ = rig.landing_sensor.get_data("distance_to_image_plane")
    if raw is None:
        raise RuntimeError("Bin landing camera returned no depth frame during visual settle")
    depth = np.asarray(raw.numpy(), dtype=np.float32).squeeze().copy()
    if depth.shape != _DEPTH_SHAPE:
        raise ValueError(f"Unexpected bin depth shape: {depth.shape}")
    return depth


def visual_settle_hold(rig, kind, open_applied_index, cfg, fallback_target_s, min_park_s=0.14):
    """Hold at standby until overhead bin depth shows the piece has come to rest.

    Returns a compact telemetry dict (renders, quiet_time_s, total_settle_s, timed_out).
    """
    from cup_scene import DT

    if getattr(rig, "landing_sensor", None) is None:
        elapsed_s = (len(rig.trace) - open_applied_index) * DT
        wait_s = max(float(min_park_s), float(fallback_target_s) - elapsed_s)
        rig._observe_next_hold = getattr(rig, "early_scan", None) is not None
        rig.move(wait_s, rig.target, 0.04)
        return dict(mode="fallback", renders=0, total_settle_s=round((len(rig.trace) - open_applied_index) * DT, 4))

    poll_ticks = int(cfg.get("poll_ticks", 6))
    px_thresh_m = float(cfg.get("px_thresh_m", 0.0020))
    max_changed_px = int(cfg.get("max_changed_px", 0))
    max_diff_m = float(cfg.get(f"max_diff_{kind}_m", cfg.get("max_diff_m", 0.0005)))
    consec_req = int(cfg.get(f"consec_quiet_{kind}", cfg.get("consec_quiet", 1)))
    min_settle_s = float(cfg.get(f"min_settle_{kind}_s", cfg.get("min_settle_s", 0.64)))
    max_settle_s = float(cfg.get(f"max_settle_{kind}_s", cfg.get("max_settle_s", 1.42)))
    tail_quiet_s = float(cfg.get(f"tail_quiet_{kind}_s", cfg.get("tail_quiet_s", 0.23)))
    tail_after_motion_s = float(cfg.get(f"tail_motion_{kind}_s", cfg.get("tail_motion_s", 0.24)))
    pre_delay_s = float(cfg.get("pre_delay_s", 0.0))

    # Optional brief wait before baseline frame if return finished unusually early.
    if pre_delay_s > 0.0:
        rig.move(pre_delay_s, rig.target, 0.04)

    prev_d = _capture_bin_depth(rig)
    renders = 1
    quiet_streak = 0
    saw_motion = False
    quiet_detected_s = None

    while True:
        elapsed_s = (len(rig.trace) - open_applied_index) * DT
        # Leave at least min_park_s (for early_scan) before hitting max_settle_s.
        if elapsed_s + poll_ticks * DT + min_park_s >= max_settle_s:
            break
        rig.move(poll_ticks * DT, rig.target, 0.04)
        cur_d = _capture_bin_depth(rig)
        renders += 1
        mask = _bin_mask(cur_d, kind) | _bin_mask(prev_d, kind)
        diff = np.abs(cur_d - prev_d)[mask]
        if diff.size > 0:
            changed_px = int(np.count_nonzero(diff > px_thresh_m))
            peak_diff = float(diff.max())
        else:
            changed_px = 0
            peak_diff = 0.0
        prev_d = cur_d
        if changed_px <= max_changed_px and peak_diff < max_diff_m:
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
        saw_motion=saw_motion,
        quiet_detected_s=None if quiet_detected_s is None else round(quiet_detected_s, 4),
        total_settle_s=round(total_s, 4),
        timed_out=quiet_detected_s is None,
    )
