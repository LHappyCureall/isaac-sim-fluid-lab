"""CPU motion/contract checks only; no liquid simulation or spill remedy claim."""

import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
for directory in list((ROOT / "extscache").glob("omni.kit.pip_archive-*/pip_prebundle")) + [ROOT / "exts/omni.pip.compute/pip_prebundle"]:
    if directory.is_dir():
        sys.path.insert(0, str(directory))
import numpy as np
import upstream_control as control


def geometry():
    path = ROOT / "assets/robot_testtube_pour/scripts/mouth_pivot_lift_geometry.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "6f5ee0f694958ede3f111b1d27134c6571c4d7ef0ce5dae96425c4829638bfa9":
        raise ValueError("The actual frozen geometry is required")
    spec = importlib.util.spec_from_file_location("upstream40_cpu_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_geometry(module.DEFAULT_CACHE_FILE, module.DEFAULT_CACHE_SHA256)


def controller(speed=None, accel=6.):
    return control.TargetPourController(geometry(), policy=control.CorrectionPolicy(
        coarse_retract_tilt_deg_s=speed, coarse_retract_u_accel_cap=accel, condition_seed=199308))


def rollout(instance, u, velocity, *, cap_seconds=5., start_t=2.):
    dt = 1. / 60.
    maximum_ratio = maximum_acceleration = maximum_retract_tilt = 0.
    continuity = []
    for step in range(1, int(cap_seconds * 60) + 1):
        t = start_t + (step - 1) * dt
        instance._fast_coarse_return_command(t, u, velocity, dt)
        segment = instance._segments[-1]
        actual_start = instance._evaluate(segment, t)
        continuity.append((actual_start[0] == u, actual_start[1] == velocity))
        for sample_t in np.linspace(t, t + dt, 5):
            source, rate, acceleration, _ = instance._evaluate(segment, sample_t)
            derivative = instance.geometry.joint_derivative(source)
            second = instance.geometry.joint_second_derivative(source)
            ratio = float(np.max(np.abs(derivative * rate) / instance.geometry.JOINT_VELOCITY_LIMITS_RAD_S))
            actual_acceleration = float(np.max(np.abs(second * rate ** 2 + derivative * acceleration)))
            maximum_ratio = max(maximum_ratio, ratio)
            maximum_acceleration = max(maximum_acceleration, actual_acceleration)
            maximum_retract_tilt = max(maximum_retract_tilt,
                -math.degrees(instance.geometry.angle_derivative(source)) * rate)
        u, velocity, _, _ = instance._evaluate(segment, t + dt)
        if u <= instance.geometry.PREPARE_END_U + 1e-12 and abs(velocity) < 1e-9:
            break
    return {"reached_anchor": u <= instance.geometry.PREPARE_END_U + 1e-12 and abs(velocity) < 1e-9,
        "physical_s": step * dt, "max_joint_speed_ratio": maximum_ratio,
        "max_joint_acceleration": maximum_acceleration, "max_retract_tilt_deg_s": maximum_retract_tilt,
        "all_continuous": all(all(item) for item in continuity), "final_u": u, "final_u_velocity": velocity}


class PolicyContract(unittest.TestCase):
    def test_legacy_is_none_plus_exact_acceleration6(self):
        profile = control.CorrectionPolicy()
        self.assertIsNone(profile.coarse_retract_tilt_deg_s)
        self.assertEqual(profile.coarse_retract_u_accel_cap, 6.)
        for acceleration in (2., 3., 5.999):
            with self.assertRaises(ValueError):
                control.CorrectionPolicy(coarse_retract_u_accel_cap=acceleration)

    def test_candidate_finite_unit_ranges_reject_bool_and_nonfinite(self):
        for speed, acceleration in ((20., 2.), (30., 3.), (45., 3.), (60., 6.)):
            profile = control.CorrectionPolicy(coarse_retract_tilt_deg_s=speed, coarse_retract_u_accel_cap=acceleration)
            self.assertEqual(profile.coarse_retract_tilt_deg_s, speed)
            self.assertEqual(profile.coarse_retract_u_accel_cap, acceleration)
        for speed in (19.999, 60.001, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                control.CorrectionPolicy(coarse_retract_tilt_deg_s=speed)
        for acceleration in (1.99, 6.01, True, None, float("nan")):
            with self.assertRaises(ValueError):
                control.CorrectionPolicy(coarse_retract_tilt_deg_s=30., coarse_retract_u_accel_cap=acceleration)

    def test_first_retry_coarse_target_clock_and_solver_independent_constants_are_fixed(self):
        for kwargs in ({"first_approach_tilt_deg": 87.}, {"first_approach_tilt_deg": 87.05},
                {"retry_approach_tilt_deg": 87.3}, {"coarse_dose_tilt_deg_s": 25.6},
                {"enable_retry": False}, {"target_ml": 30.}, {"deadline_s": 5.}):
            with self.assertRaises(ValueError):
                control.CorrectionPolicy(**kwargs)
        profile = control.CorrectionPolicy(coarse_retract_tilt_deg_s=30., coarse_retract_u_accel_cap=3.)
        self.assertEqual(profile.coarse, control.FIXED_COARSE)
        self.assertEqual(profile.coarse["return_fraction"], 1.)
        self.assertEqual(profile.maximum_cycles, 2)

    def test_only_new_retract_parameters_differ_and_all_fine_actions_match(self):
        baseline = control.CorrectionPolicy()
        candidate = control.CorrectionPolicy(coarse_retract_tilt_deg_s=30., coarse_retract_u_accel_cap=3.)
        self.assertEqual(baseline.coarse, candidate.coarse)
        differences = {key for key in baseline.params if baseline.params[key] != candidate.params[key]}
        self.assertEqual(differences, {"coarse_retract_mode", "coarse_retract_tilt_deg_s", "coarse_retract_u_accel_cap"})
        frozen = control.balanced.CorrectionPolicy(first_approach_tilt_deg=87.1)
        for key in ("approach_tilt_deg", "retry_approach_tilt_deg", "approach_tilt_deg_s", "action_delta_deg",
                "action_tilt_deg_s", "hold_seconds", "backoff_delta_deg", "backoff_tilt_deg_s",
                "anchor_return_tilt_deg_s", "quiet_seconds", "maximum_measurement_hold_s"):
            self.assertEqual(candidate.params[key], frozen.params[key])

    def test_actor_and_ancestry_metadata_do_not_impersonate_old_actor(self):
        instance = controller(30., 3.)
        metadata = instance._metadata()
        self.assertEqual(instance.status["policy_name"], control.POLICY_KIND)
        self.assertEqual(metadata["upstream40_controller_source_sha256"], control._SOURCE_SHA256)
        self.assertEqual(metadata["upstream40_parent_controller_source_sha256"], control.PARENT_SHA256)
        self.assertEqual(metadata["upstream40_condition_seed"], 199308)
        self.assertNotIn("balanced40_controller_source_sha256", metadata)
        self.assertFalse(metadata["only_first_angle_varies"])
        self.assertTrue(metadata["only_upstream_coarse_retract_varies"])
        self.assertTrue(metadata["incoming_forward_velocity_is_braked_continuously"])


class MotionContract(unittest.TestCase):
    def test_baseline_retract_delegates_exact_original_segments_commands_and_future(self):
        instance = controller()
        prior = control.balanced.TargetPourController(instance.geometry,
            policy=control.balanced.CorrectionPolicy(first_approach_tilt_deg=87.1))
        u, velocity, t, dt = 1.7461818994483134, .23047565250513116, 2.2333333333333334, 1 / 60.
        for _ in range(24):
            instance._fast_coarse_return_command(t, u, velocity, dt)
            prior._fast_coarse_return_command(t, u, velocity, dt)
            self.assertEqual(instance._segments, prior._segments)
            self.assertEqual(instance._times, prior._times)
            self.assertEqual(instance._last_command, prior._last_command)
            for sample in (t, t + dt / 4, t + dt, t + .4):
                self.assertEqual(instance.motion_state(sample), prior.motion_state(sample))
            u, velocity, _, _ = prior.motion_state(t + dt)
            t += dt

    def test_real_seen_cut_reversal_is_continuous_and_joint_safe_at240hz(self):
        instance = controller(30., 3.)
        original_global_accel = instance.max_acceleration
        result = rollout(instance, 1.7461818994483134, .23047565250513116)
        self.assertTrue(result["reached_anchor"])
        self.assertTrue(result["all_continuous"])
        self.assertLessEqual(result["max_joint_speed_ratio"], .999 + 1e-9)
        self.assertLessEqual(result["max_joint_acceleration"], 24. + 1e-8)
        self.assertLessEqual(result["max_retract_tilt_deg_s"], 30. + 1e-9)
        self.assertLess(result["physical_s"], 1.)
        self.assertEqual(instance.max_acceleration, original_global_accel)
        self.assertEqual(instance.policy.params["return_fraction"], 1.)

    def test_actual_geometry_cut_angle_grid_incoming_brake_and_return_are_safe(self):
        for angle in (90., 94.66520765267533, 100., 110.):
            for speed in (20., 30., 45.):
                instance = controller(speed, 3.)
                u = instance.geometry.u_for_tilt(angle)
                derivative = math.degrees(instance.geometry.angle_derivative(u))
                incoming = min(.25, 24.8 / max(abs(derivative), 1e-9))
                result = rollout(instance, u, incoming)
                self.assertTrue(result["reached_anchor"], (angle, speed, result))
                self.assertTrue(result["all_continuous"])
                self.assertLessEqual(result["max_joint_speed_ratio"], .999 + 1e-9)
                self.assertLessEqual(result["max_joint_acceleration"], 24. + 1e-8)
                self.assertLessEqual(result["max_retract_tilt_deg_s"], speed + 1e-8)

    def test_new_commit_does_not_zero_positive_incoming_velocity(self):
        instance = controller(30., 3.)
        t, u, incoming = 2., 1.7461818994483134, .23047565250513116
        instance._fast_coarse_return_command(t, u, incoming, 1 / 60.)
        self.assertEqual(instance.motion_state(t)[:2], (u, incoming))
        self.assertGreater(instance.motion_state(t + 1 / 60.)[1], 0.)
        self.assertLess(instance.motion_state(t + 1 / 60.)[1], incoming)
        self.assertEqual(instance._last_command["command_source_velocity"], incoming)

    def test_future_queries_brake_purely_without_new_commands_or_unsafe_motion(self):
        instance = controller(30., 3.)
        t, u, incoming = 2., 1.7461818994483134, -.25
        instance._fast_coarse_return_command(t, u, incoming, 1 / 60.)
        times, segments = list(instance._times), list(instance._segments)
        for future in np.linspace(t, t + 1.5, 361):
            motion = instance.kinematics(float(future))
            self.assertTrue(np.isfinite(motion["joint_position_rad"]).all())
            self.assertLessEqual(max(abs(q) for q in motion["joint_acceleration_rad_s2"]), 25. + 1e-8)
            qd = np.asarray(motion["joint_velocity_rad_s"])
            self.assertLessEqual(float(np.max(np.abs(qd) / instance.geometry.JOINT_VELOCITY_LIMITS_RAD_S)), 1. + 1e-9)
            self.assertGreaterEqual(motion["u"], instance.geometry.PREPARE_END_U)
        self.assertEqual(instance._times, times)
        self.assertEqual(instance._segments, segments)

    def test_prepare_coarse_actions_fine_steps_and_exact_home_clock_stay_identical(self):
        legacy, candidate = controller(), controller(30., 3.)
        observation = {"target_ml": 40., "received_ml": 28., "inflight_ml": .6, "flow_ml_s": 3.}
        self.assertEqual(legacy.policy.act(observation), candidate.policy.act(observation))
        self.assertEqual(legacy.policy.act(observation)["requested_tilt_deg_s"], 24.8)
        np.testing.assert_array_equal(legacy.geometry.joint_positions(legacy.source_time(0.)),
            candidate.geometry.joint_positions(candidate.source_time(0.)))
        anchor = legacy.geometry.PREPARE_END_U
        self.assertEqual(legacy._duration_for_step(anchor, legacy.geometry.u_for_tilt(87.1), 6.),
            candidate._duration_for_step(anchor, candidate.geometry.u_for_tilt(87.1), 6.))
        for item in (legacy, candidate):
            item._start_reverse_prepare_clock(20., anchor)
        for moment in np.linspace(20., 20. + anchor + .3, 120):
            self.assertEqual(legacy.motion_state(float(moment)), candidate.motion_state(float(moment)))
        self.assertEqual(candidate.motion_state(20. + anchor + .3)[:3], (0., 0., 0.))


if __name__ == "__main__":
    unittest.main()
