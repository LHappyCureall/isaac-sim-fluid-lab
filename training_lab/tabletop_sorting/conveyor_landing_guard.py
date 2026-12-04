"""Use predicted stack clearance to break near ties between box landing lanes."""

from conveyor_landing_choice import BIN_FLOOR_M
from conveyor_refined_vision import REFERENCE_Z_M
from run_sorting import RIM


PROFILE = {"min_extra_clearance_m": .003}


def guard_lane(view, kind, scheduled, chosen, selection, profile):
    """Prefer the observed lower lane if the estimated resting centre reaches the rim."""
    if kind != "box" or chosen != scheduled or not selection or not selection["visible"]:
        return chosen
    pile_m = selection["scheduled_height_m"]
    if pile_m is None:
        return chosen
    # Depth heights are relative to the bin floor. Thickness comes from the
    # observed pickup surface above the belt. Both measurements precede motion.
    thickness_m = max(0., view["z"] - REFERENCE_Z_M)
    centre_z_m = BIN_FLOOR_M + pile_m + .5 * thickness_m
    gain_m = pile_m - selection["lowest_height_m"]
    if centre_z_m >= RIM and gain_m >= profile["min_extra_clearance_m"]:
        return selection["lowest_lane_m"]
    return chosen
