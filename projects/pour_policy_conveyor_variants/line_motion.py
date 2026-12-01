"""Clock and rigid trajectories for two consecutive A/B lots on an indexing conveyor."""
import math

import numpy as np
from mouth_pivot_fast_geometry import _quaternion_xyzw


PERIOD = 9.6
INDEX = 1.6
APPROACH = 2.15
TIP = 1.25
DWELL = 0.85
RETRACT = 1.15
HOME = 2.15
STROKE = INDEX + APPROACH + TIP + DWELL + RETRACT + HOME
DT = 1 / 60
N_CUPS = 4
PITCH = .18
QT = .019683
TARGET = 10.
KNOTS = np.array([16.68704, 26.68704, 36.68704, 46.68704])


def ease(x):
    x = min(1., max(0., x))
    return x**3 * (10 + x * (-15 + 6*x))


class Carrier:
    count = N_CUPS
    pitch = PITCH
    max_speed = 1.875 * PITCH / INDEX

    def __init__(self, station):
        self.station = np.asarray(station, dtype=float)
        self.origins = np.tile(self.station, (self.count, 1))
        self.origins[:, 1] -= (np.arange(self.count) + 1) * self.pitch

    def location(self, t):
        block = min(self.count, max(0, int((t + 1e-10) / PERIOD)))
        x = min(1., max(0., (t - block*PERIOD) / INDEX))
        return self.pitch * (block + ease(x)), self.pitch * 30*x*x*(1-x)**2 / INDEX

    def speed(self, t):
        return self.location(t)[1]

    def centers(self, t):
        centers = self.origins.copy()
        centers[:, 1] += self.location(t)[0]
        return centers


def equilibrium_curve(g):
    """Retained volume estimate for a static free surface meeting the low lip."""
    z = (np.arange(480)+.5) * g.TUBE_LENGTH / 480
    r = g.TUBE_RADIUS
    section = np.sqrt(np.maximum(0., r*r - np.minimum(z-r, 0.)**2))
    angles = np.linspace(76, 89.95, 450)
    x = (r - (g.TUBE_LENGTH-z)[None, :] / np.tan(np.radians(angles))[:, None]) / section
    x = np.clip(x, -1., 1.)
    area = section**2 * (np.arccos(x) - x*np.sqrt(1.-x*x))
    return angles, area.sum(axis=1) * g.TUBE_LENGTH / len(z) * 1e6


class DispenseMotion:
    def __init__(self, g, offsets):
        self.g = g
        self.offsets = np.array(offsets, dtype=float)
        self.knots = np.array(KNOTS, dtype=float)
        self.angles, self.volumes = equilibrium_curve(g)
        self.tip_u = g.PREPARE_END_U
        self.events = []

    def assign_cup(self, cup, tube_n, target=None):
        dose = TARGET if target is None else float(target)
        remaining = tube_n * QT - dose
        geom = np.interp(remaining, self.volumes[::-1], self.angles[::-1])
        knots = self.knots if len(self.knots) == len(self.offsets) else KNOTS
        correction = np.interp(remaining, knots, self.offsets)
        angle = float(np.clip(geom + correction, 78.05, 108.))
        self.tip_u = self.g.u_for_tilt(angle)
        self.events.append(dict(cup=cup, source_start_ml=tube_n*QT,
                                target_ml=dose, desired_retained_ml=remaining, peak_deg=angle,
                                geometric_deg=float(geom)))

    def clock(self, t):
        g = self.g
        block = int((t + 1e-10) / PERIOD)
        x = t - block * PERIOD
        if block >= N_CUPS or x < INDEX:
            return 0., "index" if block <= N_CUPS and x < INDEX else "home"
        x -= INDEX
        if x < APPROACH:
            return g.PREPARE_END_U * x/APPROACH, "prepare"
        x -= APPROACH
        delta = self.tip_u - g.PREPARE_END_U
        if x < TIP:
            return g.PREPARE_END_U + delta * ease(x/TIP), "tilt"
        x -= TIP
        if x < DWELL:
            return self.tip_u, "dwell"
        x -= DWELL
        if x < RETRACT:
            return self.tip_u - delta * ease(x/RETRACT), "retract"
        x -= RETRACT
        if x < HOME:
            return g.PREPARE_END_U * (1.-x/HOME), "return"
        return 0., "home"

    def joints(self, t):
        return self.g.joint_positions(self.clock(t)[0])

    def matrix(self, t):
        return self.g._hand_matrix(self.joints(t)) @ self.g._HAND_TO_TUBE

    def pose(self, t):
        m = self.matrix(t)
        return m[:3, 3], _quaternion_xyzw(m[:3, :3])
