"""Open-loop box landing patterns calibrated by sorting complete physical orders."""


# Index by the number of previously commanded box throws in the current order.
# Consecutive throws go to distant locations; all 12 slots occur once per cycle.
# These are intended landing rows, not a measurement of the current pile.
SLOTS = (
    (1, 1), (3, 2), (0, 0), (2, 2), (3, 0), (0, 2),
    (2, 0), (0, 1), (2, 1), (1, 2), (3, 1), (1, 0),
)

EARLY = {
    "mode": "early_thick",
    "thick_threshold_m": .024,
    "thick_open_y_m": .029,
}
SPREAD = {
    "mode": "spread_rows",
    "thick_threshold_m": .024,
    "thick_open_y_m": .029,
    "lateral_m": [-.055, -.018, .018, .055],
    "open_y_m": [.017, .027, .037],
    "swing_z_m": [.255, .280, .300],
}


def box_target(profile, previous_throws, thickness_m, lane_m, open_y_m, swing_z_m):
    """Take camera thickness and command history only; return X offset, open Y, swing Z."""
    thick = thickness_m >= profile["thick_threshold_m"]
    if profile["mode"] == "early_thick":
        if thick:
            open_y_m = min(open_y_m, profile["thick_open_y_m"])
    elif profile["mode"] == "spread_rows":
        column, row = SLOTS[previous_throws % len(SLOTS)]
        lane_m = profile["lateral_m"][column]
        open_y_m = profile["open_y_m"][row]
        swing_z_m = profile["swing_z_m"][row]
        if thick:
            open_y_m = min(open_y_m, profile["thick_open_y_m"])
    else:
        raise ValueError(f"Unknown box landing profile: {profile['mode']}")
    return lane_m, open_y_m, swing_z_m
