"""Select a 2D (row, lane) throw target from the overhead bin depth camera."""
import numpy as np

from conveyor_landing_choice import BIN_FLOOR_M, CAMERA_XYZ


# Two gentle depth-guided 2D landing selectors calibrated on development orders only.
# Both keep throw height <= 0.305 m to avoid high-energy back-wall rebounds while
# spreading pieces across front, middle, and safe back landing zones using the
# existing synchronized overhead bin depth camera (zero extra renders or sim ticks).
PROFILES = {
    "corridor_2d_v4": {
        "version": "bin_depth_2d_v4",
        "rx_m": .026,
        "ry_m": .032,
        "quantile": .85,
        "mean_weight": .40,
        "min_gain_m": .005,
        "tie_band_m": .003,
        "row_penalty_m": .000,
        "corridor_rx_m": .030,
        "corridor_back_m": .055,
        "corridor_fwd_m": .025,
        "corridor_q": .95,
        "clearance_limit_m": .154,
        "corridor_weight": 4.0,
    },
    "corridor_wide_2d_v4": {
        "version": "bin_depth_2d_v4",
        "rx_m": .028,
        "ry_m": .034,
        "quantile": .90,
        "mean_weight": .35,
        "min_gain_m": .004,
        "tie_band_m": .003,
        "row_penalty_m": .000,
        "corridor_rx_m": .034,
        "corridor_back_m": .060,
        "corridor_fwd_m": .028,
        "corridor_q": .96,
        "clearance_limit_m": .151,
        "corridor_weight": 6.0,
    },
}

# V1 rows retained for backward compatibility with earlier checkpoints.
BOX_ROWS_V1 = {
    "normal": (
        (0, .019, .268, .132),
        (1, .031, .295, .160),
        (2, .037, .315, .195),
    ),
    "thick_box": (
        (0, .015, .268, .136),
        (1, .022, .295, .155),
        (2, .028, .320, .184),
    ),
}

ROUND_ROWS_V1 = {
    "thin_round": (
        (0, .032, .295, .126),
    ),
    "normal": (
        (0, .026, .285, .130),
        (1, .032, .300, .156),
        (2, .035, .320, .184),
    ),
}

# V2 gentle rows: cap throw_height <= 0.305 m so pieces land cleanly across the bin
# without slamming the back wall or rebounding onto mid-bin stacks.
BOX_ROWS_V2 = {
    "normal": (
        (0, .019, .268, .130),
        (1, .031, .292, .152),
        (2, .036, .305, .174),
    ),
    "thick_box": (
        (0, .015, .268, .132),
        (1, .021, .290, .155),
        (2, .025, .305, .175),
    ),
}

ROUND_ROWS_V2 = {
    "thin_round": (
        (0, .032, .295, .124),
    ),
    "normal": (
        (0, .026, .282, .129),
        (1, .031, .295, .148),
        (2, .033, .305, .168),
    ),
}

BOX_LANES = (-.052, -.026, 0., .026, .052)
THICK_BOX_LANES = (-.044, -.022, 0., .022, .044)
ROUND_LANES = (-.046, -.023, 0., .023, .046)
ROUND_LANES_V3 = (-.036, -.018, 0., .018, .036)
THIN_ROUND_LANES = (-.036, -.018, 0., .018, .036)

# Interior safety masks stay 4 mm inside inner bin walls so wall tops never
# enter the pile-height estimate.
BOX_INTERIOR_X = .093
BOX_INTERIOR_Y = .085
ROUND_INTERIOR_R = .088
ROUND_CENTER_LIMIT_R = .056
ROUND_CENTER_LIMIT_R_V3 = .046


def rows_for(kind, mode, default_release_y, default_throw_height, version="bin_depth_2d_v4"):
    if version.startswith("soft_2d"):
        from conveyor_soft_motion import soft_rows_for
        return soft_rows_for(kind, mode, default_release_y, default_throw_height, version)
    box_table = BOX_ROWS_V1 if version == "bin_depth_2d_v1" else BOX_ROWS_V2
    round_table = ROUND_ROWS_V1 if version == "bin_depth_2d_v1" else ROUND_ROWS_V2
    round_lanes = ROUND_LANES_V3 if version in ("bin_depth_2d_v3", "bin_depth_2d_v4", "bin_depth_2d_v5", "bin_depth_2d_v5_nocorr") else ROUND_LANES
    if kind == "box":
        lanes = THICK_BOX_LANES if (mode == "thick_box" and version in ("bin_depth_2d_v5", "bin_depth_2d_v5_nocorr")) else BOX_LANES
        return box_table["thick_box" if mode == "thick_box" else "normal"], lanes
    if mode == "thin_round":
        return round_table["thin_round"], THIN_ROUND_LANES
    if mode == "tall_round":
        return ((0, default_release_y, default_throw_height, .142),), round_lanes
    return round_table["normal"], round_lanes


def choose_target_2d(depth, kind, bin_xy, mode, scheduled_height, scheduled_release_y, scheduled_lane, profile,
                     *, thickness_m=.024):
    """Score a 2D grid of (row, lane) footprints in world coordinates from bin depth."""
    if depth.ndim != 2 or depth.shape != (144, 240):
        raise ValueError(f"Unexpected landing camera depth shape: {depth.shape}")
    height, width = depth.shape
    cx, cy, cz = CAMERA_XYZ
    bx, by = bin_xy
    v, u = np.ogrid[:height, :width]
    valid = np.isfinite(depth) & (depth >= cz - .235) & (depth <= cz - BIN_FLOOR_M + .004)
    d = np.where(valid, depth, 0.)
    x = cx + (u + .5 - width / 2) * d / width
    y = cy - (v + .5 - height / 2) * d / width
    z = cz - d
    if kind == "box":
        interior = valid & (np.abs(x - bx) <= BOX_INTERIOR_X) & (np.abs(y - by) <= BOX_INTERIOR_Y)
    else:
        interior = valid & (((x - bx) ** 2 + (y - by) ** 2) <= ROUND_INTERIOR_R ** 2)

    version = profile.get("version", "bin_depth_2d_v1")
    rx = profile.get("rx_m", profile.get("patch_radius_m", .028))
    ry = profile.get("ry_m", profile.get("patch_radius_m", .028))
    quantile = profile["quantile"]
    mean_w = profile["mean_weight"]
    row_penalty = profile.get("row_penalty_m", 0.)
    px_per_m = width / (cz - BIN_FLOOR_M)
    min_pixels = int(.45 * np.pi * (rx * px_per_m) * (ry * px_per_m))

    use_corridor = version in ("bin_depth_2d_v4", "bin_depth_2d_v5") or version.startswith("soft_2d")
    corridor_rx = profile.get("corridor_rx_m", .030)
    corridor_back = profile.get("corridor_back_m", .055)
    corridor_fwd = profile.get("corridor_fwd_m", .025)
    corridor_q = profile.get("corridor_q", .95)
    clearance_limit = profile.get("clearance_limit_m", .154)
    corridor_w = profile.get("corridor_weight", 4.0)

    rows, lanes = rows_for(kind, mode, scheduled_release_y, scheduled_height, version)
    sched_row = min(rows, key=lambda r: abs(r[2] - scheduled_height) + abs(r[1] - scheduled_release_y))
    sched_aim_y = sched_row[3]

    def measure(lane, aim_y):
        patch = interior & ((((x - bx - lane) / rx) ** 2 + ((y - aim_y) / ry) ** 2) <= 1.)
        values = np.maximum(0., z[patch] - BIN_FLOOR_M)
        if values.size < min_pixels:
            return None
        return float(mean_w * np.mean(values) + (1. - mean_w) * np.quantile(values, quantile))

    def corridor_hazard(lane, aim_y):
        if not use_corridor:
            return 0., 0.
        y_lo = max(by - .078, aim_y - corridor_back)
        y_hi = min(by + .078, aim_y + corridor_fwd)
        strip = interior & (np.abs(x - bx - lane) <= corridor_rx) & (y >= y_lo) & (y <= y_hi)
        values = np.maximum(0., z[strip] - BIN_FLOOR_M)
        if values.size < 20:
            return 0., 0.
        peak = float(np.quantile(values, corridor_q))
        est_centre_z = BIN_FLOOR_M + peak + .5 * max(0., thickness_m)
        excess = max(0., est_centre_z - clearance_limit)
        return corridor_w * excess, peak

    round_limit = ROUND_CENTER_LIMIT_R_V3 if (version in ("bin_depth_2d_v3", "bin_depth_2d_v4", "bin_depth_2d_v5", "bin_depth_2d_v5_nocorr") or version.startswith("soft_2d")) else ROUND_CENTER_LIMIT_R
    candidates = []
    for row_idx, rel_y, thr_z, aim_y in rows:
        for lane in lanes:
            if kind == "round" and np.hypot(lane, aim_y - by) > round_limit:
                continue
            pile = measure(lane, aim_y)
            if pile is not None:
                hazard, c_peak = corridor_hazard(lane, aim_y)
                effective = pile + hazard + (row_penalty if row_idx == 2 else 0.)
                dist_sched = float(np.hypot(lane - scheduled_lane, aim_y - sched_aim_y))
                dist_center = float(np.hypot(lane, aim_y - by))
                candidates.append((effective, pile, dist_sched, dist_center, row_idx, lane, rel_y, thr_z, aim_y, c_peak))

    sched_pile = measure(scheduled_lane, sched_aim_y)
    sched_hazard, _ = corridor_hazard(scheduled_lane, sched_aim_y)
    sched_eff = None if sched_pile is None else sched_pile + sched_hazard
    if not candidates:
        return scheduled_lane, scheduled_release_y, scheduled_height, {
            "visible": False, "used": False, "expected_y_m": sched_aim_y,
            "scheduled_row": sched_row[0], "chosen_row": sched_row[0], "valid_targets": 0,
        }

    lowest_eff = min(c[0] for c in candidates)
    tie_band = profile.get("tie_band_m", .002)
    near_lowest = [c for c in candidates if c[0] <= lowest_eff + tie_band]
    best = min(near_lowest, key=lambda c: (c[2], c[3], c[0]))
    best_eff, best_pile, _, _, best_row, best_lane, best_rel_y, best_thr_z, best_aim_y, best_c_peak = best

    sched_allowed = (kind == "box" or np.hypot(scheduled_lane, sched_aim_y - by) <= round_limit)
    use = (not sched_allowed or sched_eff is None
           or (sched_eff - best_eff) >= profile["min_gain_m"])
    if use:
        lane, rel_y, thr_z, aim_y, chosen_row, chosen_pile, chosen_c_peak = (
            best_lane, best_rel_y, best_thr_z, best_aim_y, best_row, best_pile, best_c_peak)
    else:
        lane, rel_y, thr_z, aim_y, chosen_row, chosen_pile, chosen_c_peak = (
            scheduled_lane, sched_row[1], sched_row[2], sched_aim_y, sched_row[0], sched_pile,
            corridor_hazard(scheduled_lane, sched_aim_y)[1])

    changed = (lane != scheduled_lane or rel_y != scheduled_release_y or thr_z != scheduled_height)
    return lane, rel_y, thr_z, {
        "visible": True,
        "used": bool(changed),
        "expected_y_m": aim_y,
        "scheduled_height_m": sched_pile,
        "lowest_height_m": best_pile,
        "chosen_height_m": chosen_pile,
        "corridor_peak_m": chosen_c_peak,
        "valid_lanes": len({c[5] for c in candidates}),
        "valid_targets": len(candidates),
        "lowest_lane_m": best_lane,
        "scheduled_row": sched_row[0],
        "chosen_row": chosen_row,
    }


def measure_landing_2d(rig, kind, bin_xy, mode, scheduled_height, scheduled_release_y, scheduled_lane, profile,
                       *, thickness_m=.024):
    depth, _ = rig.landing_sensor.get_data("distance_to_image_plane")
    if depth is None:
        raise RuntimeError("Destination camera has no synchronized depth after station acquisition")
    return choose_target_2d(depth.numpy().squeeze(), kind, bin_xy, mode,
                            scheduled_height, scheduled_release_y, scheduled_lane, profile,
                            thickness_m=thickness_m)
