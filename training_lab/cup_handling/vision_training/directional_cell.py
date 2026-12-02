"""Three independent first approaches with passive, pre-contact XY measurements."""
import numpy as np

from panda_ik import fk
from regrasp_cell import RegraspCell


class DirectionalCell(RegraspCell):
    measuring = None

    def run_directions(self, case, offsets_mm, camera, threshold, policy, collect=False):
        self.offsets_mm = offsets_mm
        row = self.run_order(case, None, camera, threshold, policy, collect)
        row["first_pick_offsets_mm"] = offsets_mm
        return row

    def grasp(self, n, pick):
        if self.rescan_name == n:
            return super().grasp(n, pick)
        self.measuring = n
        self.hover_errors = []
        try:
            first = np.asarray(pick) + np.asarray(self.offsets_mm[n]) / 1000
            result = super().grasp(n, first)
            adjusted = bool(np.any(result["adjustment_mm"]))
            if len(self.hover_errors) != 1 + int(adjusted):
                raise RuntimeError("Expected one initial hover and one hover per correction")
            result["before_xy_mm"] = self.hover_errors[0]
            result["after_xy_mm"] = self.hover_errors[-1]
            return result
        finally:
            self.measuring = None

    def move(self, seconds, end=None, grip=None, watch=None):
        observations = super().move(seconds, end, grip, watch)
        if self.measuring is not None and end is not None and end[2] == self.high:
            hand = fk(self.arm.get_dof_positions()[0, self.dofs])[0]["panda_hand"]
            tcp = (hand[:3, 3] + .100 * hand[:3, 2])[:2]
            actual = self.sample(self.measuring)["xyz"][:2]
            self.hover_errors.append((1000 * (actual - tcp)).tolist())
        return observations

    def order(self, case, camera, threshold, model):
        row = self.run_directions(case, case["offsets_mm"], camera, threshold, model)
        row["placed"] = sum(c["stable"] and c["carry_ok"] and c["final_ok"]
                            for c in row["cups"].values())
        return row
