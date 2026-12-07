"""Soft-landing throw kinematics and faster non-contact transit profiles."""
from conveyor_landing_2d import (
    BOX_LANES,
    ROUND_LANES_V3,
    THIN_ROUND_LANES,
)


# Two post-grasp fast-transit + extra-settling + safe-2D profiles calibrated on dev orders only.
# Both preserve approach (0.32 s), descend (0.55 s), close, and cross-return (0.46 s),
# enforce a 129.5 mm grasp height floor (11.5 mm belt clearance -> 440/440 single lifts),
# extend park_observation_s from 0.34 s to 0.38 s so slow-rocking in-bin parts finish settling,
# speed up lift (0.35 s) and pre-throw (0.58 s) with matched 0.65 m/s throw speed (+6% net rate),
# and tighten both round lanes (+/-36 mm) and thick-box outer lanes (+/-44 mm) in v5.
# - fast_settle_v4: bin_depth_2d_v5 (forward corridor peak guard ON).
# - fast_settle_v4_nocorr: bin_depth_2d_v5_nocorr (corridor guard OFF).
PROFILES = {
    "fast_settle_v4": {
        "conveyor_motion": {
            "version": "post_grasp_v3",
            "descend_s": .55,
            "lift_s": .35,
            "prethrow_s": .58,
            "throw_speed_m_s": .65,
            "park_observation_s": .38,
            "min_grasp_z_m": .1295,
        },
        "conveyor_landing_2d": {
            "version": "bin_depth_2d_v5",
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
    },
    "fast_settle_v4_nocorr": {
        "conveyor_motion": {
            "version": "post_grasp_v3",
            "descend_s": .55,
            "lift_s": .35,
            "prethrow_s": .58,
            "throw_speed_m_s": .65,
            "park_observation_s": .38,
            "min_grasp_z_m": .1295,
        },
        "conveyor_landing_2d": {
            "version": "bin_depth_2d_v5_nocorr",
            "rx_m": .026,
            "ry_m": .032,
            "quantile": .85,
            "mean_weight": .40,
            "min_gain_m": .005,
            "tie_band_m": .003,
            "row_penalty_m": .000,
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


def motion_kwargs(model, pick_profile):
    """Return toss() timing/speed keyword arguments for a model checkpoint."""
    motion = model.get("conveyor_motion")
    if not motion:
        return dict(park_observation_s=.34 if pick_profile else .55)
    return dict(
        descend_s=motion["descend_s"],
        lift_s=motion["lift_s"],
        prethrow_s=motion["prethrow_s"],
        throw_speed_m_s=motion["throw_speed_m_s"],
        park_observation_s=motion["park_observation_s"],
    )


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
