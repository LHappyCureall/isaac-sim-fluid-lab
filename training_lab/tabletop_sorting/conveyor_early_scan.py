"""Use the last nine ticks of the existing post-throw observation for optical confirmation."""
import numpy as np


PROFILE = {"version": "standby_pair_v1"}
PERIOD_S = .075  # Standard conveyor_pick camera interval.


class EarlyScan:
    def __init__(self, at_station, pick_profile):
        if not pick_profile:
            raise ValueError("Standby pre-observation requires the stop-gated conveyor_pick profile")
        self.at_station = at_station
        self.pick_profile = pick_profile
        self.tick = None
        self.view = None
        self.timing = {}

    def belt_started(self):
        # Even a brief restart breaks the stopped-belt observation pair.
        self.view = None

    def capture(self, rig, interval):
        self.tick = rig.tick
        self.interval = interval
        self.view = None
        self.timing = dict(frames=0, camera_s=0., feature_s=0.)
        if not rig.driving:
            self.view = self.at_station(rig, self.pick_profile, self.timing)

    def confirm(self, rig, timings, max_shift):
        """Return (ready, previous) for the current order's standard station loop."""
        for key, value in self.timing.items():
            timings[key] += value
        timings["early_frames"] = self.timing.get("frames", 0)
        timings["early_confirmed"] = 0
        previous, self.view = self.view, None
        self.timing = {}
        if (previous is None or rig.driving or rig.tick != self.tick + self.interval
                or (rig.ending and not rig.admissions)):
            return None, None
        current = self.at_station(rig, self.pick_profile, timings)
        if current and np.linalg.norm(np.subtract(current["xy"], previous["xy"])) < max_shift:
            timings["early_confirmed"] = 1
            return current, None
        # A valid current sighting is still the first frame for the regular pair.
        return None, current
