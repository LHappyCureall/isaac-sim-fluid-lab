"""Feedback trajectory for one Franka, one tube and two fixed receivers."""

import math
import numpy as np
from mouth_pivot_fast_geometry import _quaternion_xyzw


YAW = math.radians(22)
PREP_RATE = 0.70
DOSE_RATE = 0.14
BRAKE_S = 0.12
TRANSFER_S = 1.2
TARGETS = (20., 25.)
DT = 1 / 60


def ease(x):
    x = min(1., max(0., x))
    return x**3 * (10. + x * (-15. + 6. * x))


def cup_centers(g):
    a = np.array(g.BEAKER_CENTER)
    base = g._CACHE["base_world_matrix_col"] @ g._CACHE["origin_matrices_col"][0]
    if not np.allclose(base[:3, 2], [0, 0, 1], atol=1e-6):
        raise ValueError("The first Franka joint must rotate about world Z")
    c, s = math.cos(YAW), math.sin(YAW)
    b = a.copy()
    b[:2] = base[:2, 3] + np.array([[c, -s], [s, c]]) @ (a[:2] - base[:2, 3])
    return np.stack((a, b))


class SplitMotion:
    def __init__(self, geometry, reserves, n_source):
        self.g = geometry
        self.reserves = tuple(reserves)
        self.cup = 0
        self.phase = "prepare"
        self.begin = 0.
        self.start_tube_n = n_source
        self.home_frames = 0
        self.events = []
        self.stop_u = self.braked_u = 0.

    def clock(self, t):
        g, phase = self.g, self.phase
        x = max(0., t - self.begin)
        yaw = self.cup * YAW
        if phase == "prepare":
            start = g.LIFT_END_U if self.cup else 0.
            return min(g.PREPARE_END_U, start + PREP_RATE*x), yaw
        if phase == "dose":
            return min(g.U_MAX, g.PREPARE_END_U + DOSE_RATE*x), yaw
        if phase == "brake":
            ramp = min(x/BRAKE_S, 1.)
            extra = DOSE_RATE * BRAKE_S * (ramp/2 + math.sin(math.pi*ramp)/(2*math.pi))
            return min(g.U_MAX, self.stop_u + extra), yaw
        if phase == "retract":
            return self.braked_u + (g.PREPARE_END_U-self.braked_u)*ease(x/self.retract_s), yaw
        if phase == "settle":
            return g.PREPARE_END_U, yaw
        if phase == "to_lift":
            return max(g.LIFT_END_U, g.PREPARE_END_U - PREP_RATE*x), yaw
        if phase == "switch":
            return g.LIFT_END_U, YAW * ease(x/TRANSFER_S)
        if phase == "return_yaw":
            return g.LIFT_END_U, YAW * (1.-ease(x/TRANSFER_S))
        if phase == "lower":
            return max(0., g.LIFT_END_U-PREP_RATE*x), 0.
        return 0., 0.

    def joints(self, t):
        u, yaw = self.clock(t)
        q = self.g.joint_positions(u).copy()
        q[0] += yaw
        return q

    def matrix(self, t):
        return self.g._hand_matrix(self.joints(t)) @ self.g._HAND_TO_TUBE

    def pose(self, t):
        mat = self.matrix(t)
        return mat[:3, 3], _quaternion_xyzw(mat[:3, :3])

    def enter(self, phase, t, counts):
        self.events.append(dict(t=t, cup="AB"[self.cup], phase=phase, counts=counts.copy()))
        self.phase, self.begin = phase, t

    def update(self, t, counts, quantum):
        phase, g = self.phase, self.g
        u, _ = self.clock(t)
        elapsed = t - self.begin
        if phase == "prepare" and u >= g.PREPARE_END_U:
            self.enter("dose", t, counts)
        elif phase == "dose":
            released = (self.start_tube_n-counts["tube"])*quantum
            if released >= TARGETS[self.cup]-self.reserves[self.cup] or elapsed >= 6.:
                self.stop_u = u
                self.enter("brake", t, counts)
        elif phase == "brake" and elapsed + 1e-9 >= BRAKE_S:
            self.braked_u = u
            self.retract_s = max(.52, 1.875*(u-g.PREPARE_END_U)/.65)
            self.enter("retract", t, counts)
        elif phase == "retract" and elapsed >= self.retract_s:
            self.enter("settle", t, counts)
        elif phase == "settle" and elapsed >= .45 and counts["air"] == 0:
            self.enter("to_lift", t, counts)
        elif phase == "to_lift" and u <= g.LIFT_END_U:
            self.enter("return_yaw" if self.cup else "switch", t, counts)
        elif phase == "switch" and elapsed >= TRANSFER_S:
            self.cup = 1
            self.start_tube_n = counts["tube"]
            self.enter("prepare", t, counts)
        elif phase == "return_yaw" and elapsed >= TRANSFER_S:
            self.enter("lower", t, counts)
        elif phase == "lower" and u == 0.:
            self.enter("home", t, counts)
        elif phase == "home":
            self.home_frames = self.home_frames + 1 if counts["air"] == 0 else 0
