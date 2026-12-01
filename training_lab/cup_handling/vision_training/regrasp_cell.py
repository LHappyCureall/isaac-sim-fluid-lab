"""Instrument the existing RGB/contact-only table benchmark at the pregrasp pose."""
import numpy as np

from cell import Cell
from panda_ik import fk
from vision import predict
from regrasp_policy import correction


class RegraspCell(Cell):
    def capture(self):
        rgb, detection = super().capture()
        observed = predict(detection, self.camera_model)
        if self.rescan_name is None:
            self.stock_xy = observed
        elif self.rescan_name in observed:
            self.stock_xy[self.rescan_name] = observed[self.rescan_name]
        return rgb, detection

    def run_order(self, case, bias, camera, threshold, policy, collect=False):
        self.camera_model = camera
        self.policy = policy
        self.collect = collect
        self.rescan_name = None
        self.samples = []
        row = self.evaluate(case, camera, "retry", threshold=threshold, bias=bias)
        row["training_samples"] = self.samples
        return row

    def grasp(self, n, pick):
        retry = self.rescan_name == n
        self.rescan_name = None
        prior_tips = self.knocked.copy()
        z = self.surface + .031
        self.move(1.15, [*pick, self.high])
        hand = fk(self.arm.get_dof_positions()[0, self.dofs])[0]["panda_hand"]
        tcp = (hand[:3, 3] + .100 * hand[:3, 2])[:2]
        error = 1000 * (self.stock_xy[n] - tcp)
        # Simulation truth is used only for supervised labels, before contact.
        label = (1000 * (self.sample(n)["xyz"][:2] - tcp)) if self.collect and not retry else None
        adjustment = correction(self.policy, error)
        point = np.asarray(pick) + adjustment / 1000
        if np.any(adjustment):
            self.move(.36, [*point, self.high])
        self.used_xy = point

        self.move(1., [*point, z])
        self.move(.45, grip=self.grip)
        before = self.sample(n)
        self.move(.40, [*point, z + .022])
        probe = self.move(.15, watch=n)
        force = min(float(np.median([s["contact"][k] for s in probe])) for k in range(2))
        lift = (probe[-1]["xyz"][2] - self.surface) * 1000
        if label is not None:
            self.samples.append(dict(cup=n, rgb_minus_tcp_mm=error.tolist(),
                                     label_cup_minus_tcp_mm=label.tolist(), lifted=bool(lift >= 12),
                                     new_tip=bool(self.knocked - prior_tips)))
        return dict(probe_n=force, actual_lift_mm=lift, at_close_xy=before["xyz"][:2],
                    command_xy=point.tolist(), rgb_minus_tcp_mm=error.tolist(),
                    adjustment_mm=adjustment.tolist(), retry=retry)

    def release_and_rescan(self, pick, model, n):
        self.rescan_name = n
        return super().release_and_rescan(self.used_xy, model, n)

    def deliver(self, n, pick):
        return super().deliver(n, self.used_xy)
