"""Soft-landing throw kinematics and faster non-contact transit profiles."""
from conveyor_landing_2d import (
    BOX_LANES,
    ROUND_LANES_V3,
    THIN_ROUND_LANES,
)


# Two pre-throw-accelerated, full-settling profiles calibrated on dev orders only.
# Both capture the full 440/440-proven pre-throw speedup (lower standby z=0.215 m,
# adaptive approach_z = view_top + 42 mm, 0.27-0.28 s approach, 0.34-0.35 s descend,
# 0.23-0.24 s close, 0.25-0.26 s lift) while preserving full pre-throw settling (0.54-0.56 s
# at 0.65 m/s), full 48-tick throw (zero contacts), and EXTRA post-throw settling time
# (1.04-1.06 s after throw vs active's 1.02 s) so bin settling matches or exceeds active.
# - hyper_pure_a: ~141.0 s/order (~18.7 strict/sim min, +16.5% vs active, 1.04 s post-throw).
# - hyper_pure_b: ~144.5 s/order (~18.3 strict/sim min, +13.7% vs active, 1.06 s post-throw).
PROFILES = {
    "hyper_pure_a": {
        "conveyor_return": {
            "standby_xyz_m": [0.36, -0.129, 0.215],
            "approach_s": .27,
            "backup_s": .14,
            "cross_s": .40,
        },
        "conveyor_motion": {
            "version": "hyper_v4",
            "approach_clearance_m": .042,
            "min_approach_z_m": .186,
            "descend_s": .34,
            "close_s": .23,
            "thin_round_close_s": .27,
            "lift_z_m": .230,
            "lift_s": .25,
            "prethrow_s": .54,
            "throw_speed_m_s": .65,
            "park_observation_s": .50,
            "min_grasp_z_m": .1295,
        },
    },
    "hyper_pure_b": {
        "conveyor_return": {
            "standby_xyz_m": [0.36, -0.129, 0.215],
            "approach_s": .28,
            "backup_s": .16,
            "cross_s": .42,
        },
        "conveyor_motion": {
            "version": "hyper_v4",
            "approach_clearance_m": .042,
            "min_approach_z_m": .186,
            "descend_s": .35,
            "close_s": .24,
            "thin_round_close_s": .28,
            "lift_z_m": .235,
            "lift_s": .26,
            "prethrow_s": .56,
            "throw_speed_m_s": .65,
            "park_observation_s": .48,
            "min_grasp_z_m": .1295,
        },
    },
}

# Calibrated soft-landing rows for throw_speed = 0.58 m/s (after pilot check):
# Every row clears the front rim by >= 35 mm while keeping throw height <= 0.294 m.
SOFT_BOX_ROWS = {
    "soft_2d_v2": {
        "normal": (
            (0, .026, .266, .132),
            (1, .035, .280, .154),
            (2, .042, .294, .178),
        ),
        "thick_box": (
            (0, .020, .266, .132),
            (1, .027, .280, .154),
            (2, .034, .294, .178),
        ),
    },
}

SOFT_ROUND_ROWS = {
    "soft_2d_v2": {
        "thin_round": ((0, .035, .280, .128),),
        "normal": (
            (0, .028, .268, .132),
            (1, .035, .282, .152),
            (2, .039, .294, .170),
        ),
    },
}


def motion_kwargs(model, pick_profile, *, view_top_m=None):
    """Return toss() timing/speed keyword arguments for a model checkpoint."""
    motion = model.get("conveyor_motion")
    if not motion:
        return dict(park_observation_s=.34 if pick_profile else .55)
    kwargs = dict(
        descend_s=motion["descend_s"],
        lift_s=motion["lift_s"],
        prethrow_s=motion["prethrow_s"],
        throw_speed_m_s=motion["throw_speed_m_s"],
        park_observation_s=motion["park_observation_s"],
    )
    if "approach_z_m" in motion or ("approach_clearance_m" in motion and view_top_m is not None):
        if "approach_clearance_m" in motion and view_top_m is not None:
            min_az = motion.get("min_approach_z_m", .188)
            kwargs["approach_z_m"] = float(max(min_az, min(.265, view_top_m + motion["approach_clearance_m"])))
        else:
            kwargs["approach_z_m"] = float(motion["approach_z_m"])
    if "lift_z_m" in motion:
        kwargs["lift_z_m"] = float(motion["lift_z_m"])
    if "post_open_ticks" in motion:
        kwargs["post_open_ticks"] = int(motion["post_open_ticks"])
    return kwargs


def soft_rows_for(kind, mode, default_release_y, default_throw_height, version):
    if kind == "box":
        table = SOFT_BOX_ROWS[version]
        return table["thick_box" if mode == "thick_box" else "normal"], BOX_LANES
    table = SOFT_ROUND_ROWS[version]
    if mode == "thin_round":
        return table["thin_round"], THIN_ROUND_LANES
    if mode == "tall_round":
        return ((0, default_release_y, default_throw_height, .142),), ROUND_LANES_V3
    return table["normal"], ROUND_LANES_V3
