import unittest
import numpy as np

from hockey_track_fit import fit_motion


class PuckTrajectoryTest(unittest.TestCase):
    def test_independent_axes_and_one_control_step_extrapolation(self):
        times = np.array([4., 4.+1/30, 4.+2/30, 4.1])
        velocity = np.array([-.46, .08])
        start = np.array([.62, -.09])
        xy = start + (times-times[0])[:,None]*velocity
        now = times[-1] + 1/60
        position, fitted = fit_motion(times, xy, now)
        np.testing.assert_allclose(position, start+(now-times[0])*velocity, atol=1e-12)
        np.testing.assert_allclose(fitted, velocity, atol=1e-12)

    def test_stationary_off_axis(self):
        times = np.arange(4.)/30
        xy = np.tile([.71, .12], (4, 1))
        pos, v = fit_motion(times, xy, .12)
        np.testing.assert_allclose(pos, xy[-1], atol=1e-12)
        np.testing.assert_allclose(v, 0, atol=1e-12)
