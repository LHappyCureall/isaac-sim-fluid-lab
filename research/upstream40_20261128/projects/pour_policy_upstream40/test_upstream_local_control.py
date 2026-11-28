"""CPU contracts for a new local retract/reserve phase; no liquid outcomes invented."""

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
import upstream_local_control as gate


def geometry():
    path = ROOT / "assets/robot_testtube_pour/scripts/mouth_pivot_lift_geometry.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "6f5ee0f694958ede3f111b1d27134c6571c4d7ef0ce5dae96425c4829638bfa9":
        raise ValueError("Frozen actual geometry required")
    spec = importlib.util.spec_from_file_location("upstream_gate_cpu_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_geometry(module.DEFAULT_CACHE_FILE, module.DEFAULT_CACHE_SHA256)


def controller(reserve=0., *, legacy=False, retract=30.):
    policy = gate.CorrectionPolicy(coarse_stop_reserve_ml=reserve, condition_seed=199308,
        coarse_retract_tilt_deg_s=None if legacy else retract, coarse_retract_u_accel_cap=6. if legacy else 3.)
    return gate.TargetPourController(geometry(), policy=policy)


class Contract(unittest.TestCase):
    def test_only_new_local_retract_interval28_to31_and_acceleration3_are_allowed(self):
        for speed in (28., 29., 30., 31.):
            policy = gate.CorrectionPolicy(coarse_stop_reserve_ml=8., coarse_retract_tilt_deg_s=speed)
            self.assertEqual(policy.coarse_retract_tilt_deg_s, speed)
            self.assertEqual(policy.coarse_retract_u_accel_cap, 3.)
            self.assertEqual(policy.params["reference_completed_gate_source_sha256"], gate.REFERENCE_GATE_SHA256)
        for speed in (27.99, 31.01, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gate.CorrectionPolicy(coarse_retract_tilt_deg_s=speed)
        for acceleration in (2.9, 3.1, True):
            with self.assertRaises(ValueError):
                gate.CorrectionPolicy(coarse_retract_u_accel_cap=acceleration)

    def test_explicit_reserve_bounds_finite_and_zero_positive_contracts(self):
        for reserve in (0., 4., 6., 10., 12.):
            policy = gate.CorrectionPolicy(coarse_stop_reserve_ml=reserve)
            self.assertEqual(policy.coarse_stop_reserve_ml, reserve)
            self.assertEqual(policy.params["coarse_stop_effective_threshold_ml"], 40. - reserve)
        for reserve in (-.001, 12.001, True, None, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gate.CorrectionPolicy(coarse_stop_reserve_ml=reserve)
        gate.CorrectionPolicy(coarse_retract_tilt_deg_s=None, coarse_retract_u_accel_cap=6., coarse_stop_reserve_ml=0.)
        with self.assertRaises(ValueError):
            gate.CorrectionPolicy(coarse_retract_tilt_deg_s=None, coarse_retract_u_accel_cap=6., coarse_stop_reserve_ml=4.)

    def test_actual_target_coarse_params_bias_and_all_fine_parameters_stay_fixed(self):
        profiles = [gate.CorrectionPolicy(coarse_stop_reserve_ml=value) for value in (0., 4., 6.)]
        for policy in profiles:
            self.assertEqual(policy.target_ml, 40.)
            self.assertEqual(policy.coarse, gate.FIXED_COARSE)
            self.assertEqual(policy.coarse["stop_bias_ml"], 10.)
            self.assertEqual(policy.first_approach_tilt_deg, 87.1)
            self.assertEqual(policy.retry_approach_tilt_deg, 87.2)
            self.assertEqual(policy.deadline_s, 24.)
        for policy in profiles[1:]:
            self.assertEqual({key for key in profiles[0].params if profiles[0].params[key] != policy.params[key]},
                {"coarse_stop_reserve_ml", "coarse_stop_effective_threshold_ml"})
        for kwargs in ({"target_ml": 36.}, {"first_approach_tilt_deg": 87.}, {"coarse_dose_tilt_deg_s": 25.6},
                {"deadline_s": 5.}, {"enable_retry": False}):
            with self.assertRaises(ValueError):
                gate.CorrectionPolicy(**kwargs)

    def test_zero_reserve_returns_exact_original_actions_for_both_retract_modes(self):
        for legacy in (False, True):
            instance = controller(legacy=legacy)
            original = instance.policy.original
            self.assertEqual(instance.policy.params, original.params)
            for received in (0., 10., 20., 30., 39., 40.):
                for flow in (0., 3., 60.):
                    observation = {"target_ml": 40., "received_ml": received, "inflight_ml": 1., "flow_ml_s": flow}
                    self.assertEqual(instance.policy.act(observation), original.act(observation))
            self.assertEqual(original.params["stop_bias_ml"], 10.)

    def test_positive_reserve_only_changes_stop_from_same_real_prediction(self):
        observation = {"target_ml": 40., "received_ml": 22., "inflight_ml": 1., "flow_ml_s": 4.}
        actions = []
        for reserve in (0., 4., 6.):
            instance = controller(reserve)
            action = instance.policy.act(observation)
            actions.append(action)
            self.assertEqual(action["predicted_final_ml"], 22. + 1. + .26 * 4.)
            self.assertEqual(instance.policy.params, gate.FIXED_COARSE)
            self.assertEqual(instance.target_ml, 40.)
            self.assertEqual(instance.status["target_ml"], 40.)
            self.assertEqual(instance.status["actual_target_ml"], 40.)
            self.assertEqual(instance.status["control_target_ml"], 40.)
            self.assertEqual(instance.status["coarse_stop_effective_threshold_ml"], 40. - reserve)
        self.assertEqual([action["stop"] for action in actions], [False, False, True])
        for action in actions:
            self.assertEqual({key: value for key, value in action.items() if key != "stop"},
                {key: value for key, value in actions[0].items() if key != "stop"})
        self.assertEqual(observation["target_ml"], 40.)

    def test_exact_threshold_is_inclusive_without_measurement_or_target_relabel(self):
        instance = controller(6.)
        at = {"target_ml": 40., "received_ml": 20., "inflight_ml": 4., "flow_ml_s": 0.}
        self.assertTrue(instance.policy.act(at)["stop"])
        at["received_ml"] = 19.999999
        self.assertFalse(instance.policy.act(at)["stop"])
        at["target_ml"] = 34.
        with self.assertRaises(ValueError):
            instance.policy.act(at)

    def test_reset_has_no_nested_adapter_and_no_mutation_of_original_policy(self):
        instance = controller(4.)
        original = instance.policy.original
        for _ in range(3):
            instance.reset()
            self.assertIs(instance.policy.original, original)
            self.assertFalse(isinstance(instance.policy.original, gate._ExplicitReserveStopPolicy))
            self.assertEqual(instance.policy.params, original.params)
        self.assertEqual(instance.policy.original.params, gate.FIXED_COARSE)

    def test_actual_actor_and_stop_reserve_are_explicit_per_frame_metadata(self):
        instance = controller(6.)
        metadata = instance._metadata()
        self.assertEqual(instance.status["policy_name"], gate.POLICY_KIND)
        self.assertEqual(metadata["upstream_local_controller_source_sha256"], gate._SOURCE_SHA256)
        self.assertEqual(metadata["upstream_local_ancestor_controller_source_sha256"], gate.PARENT_SHA256)
        self.assertNotIn("upstream40_controller_source_sha256", metadata)
        self.assertEqual(metadata["actual_requested_target_ml"], 40.)
        self.assertEqual(metadata["coarse_stop_effective_threshold_ml"], 34.)
        self.assertTrue(metadata["explicit_reserve_changes_stop_only"])
        self.assertFalse(metadata["only_upstream_coarse_retract_varies"])
        self.assertTrue(metadata["upstream_retract_and_stop_reserve_experiment"])
        self.assertTrue(metadata["coarse_dose_motion_unchanged"])
        self.assertTrue(metadata["fine_motion_and_actual_target_unchanged"])

    def test_zero_reserve_legacy_and_gentle_retract_motion_are_exact_parent(self):
        for legacy in (False, True):
            instance = controller(legacy=legacy)
            prior_policy = gate.upstream.CorrectionPolicy(first_approach_tilt_deg=87.1,
                coarse_retract_tilt_deg_s=None if legacy else 30., coarse_retract_u_accel_cap=6. if legacy else 3.)
            prior = gate.upstream.TargetPourController(instance.geometry, policy=prior_policy)
            t, u, velocity = 2.2333333333333334, 1.7461818994483134, .23047565250513116
            for _ in range(50):
                for item in (instance, prior):
                    item._fast_coarse_return_command(t, u, velocity, 1 / 60.)
                self.assertEqual(instance._segments, prior._segments)
                self.assertEqual(instance._last_command, prior._last_command)
                u, velocity, _, _ = prior.motion_state(t + 1 / 60.)
                self.assertEqual(instance.motion_state(t + 1 / 60.), prior.motion_state(t + 1 / 60.))
                t += 1 / 60.
                if u <= instance.geometry.PREPARE_END_U + 1e-12 and abs(velocity) < 1e-9:
                    break

    def test_positive_reserve_never_changes_retract_fine_or_home_motion_primitives(self):
        controls = [controller(value) for value in (0., 4., 6.)]
        anchor = controls[0].geometry.PREPARE_END_U
        budgets = []
        for item in controls:
            budgets.append(item._duration_for_step(anchor, item.geometry.u_for_tilt(87.1), 6.))
            item._start_reverse_prepare_clock(20., anchor)
            self.assertEqual(item.motion_state(20. + anchor + .3)[:3], (0., 0., 0.))
        self.assertEqual(budgets[0], budgets[1])
        self.assertEqual(budgets[0], budgets[2])
        for moment in np.linspace(20., 20. + anchor + .3, 120):
            self.assertEqual(controls[0].motion_state(float(moment)), controls[1].motion_state(float(moment)))
            self.assertEqual(controls[0].motion_state(float(moment)), controls[2].motion_state(float(moment)))

    def test_retract28_29_30_31_has_continuous_incoming_brake_and_actual_q240_bounds(self):
        for cap in (28., 29., 30., 31.):
            instance = controller(8., retract=cap)
            t, u, velocity = 2.2333333333333334, 1.7461818994483134, .23047565250513116
            peak_joint_ratio = peak_joint_acceleration = peak_negative_tilt = 0.
            for _ in range(180):
                instance._fast_coarse_return_command(t, u, velocity, 1 / 60.)
                start = instance.motion_state(t)
                self.assertEqual(start[:2], (u, velocity))
                for sample in np.linspace(t, t + 1 / 60., 5):
                    state = instance.kinematics(float(sample))
                    ratio = float(np.max(np.abs(state["joint_velocity_rad_s"]) / instance.geometry.JOINT_VELOCITY_LIMITS_RAD_S))
                    peak_joint_ratio = max(peak_joint_ratio, ratio)
                    peak_joint_acceleration = max(peak_joint_acceleration,
                        max(abs(value) for value in state["joint_acceleration_rad_s2"]))
                    peak_negative_tilt = max(peak_negative_tilt,
                        -math.degrees(instance.geometry.angle_derivative(state["u"])) * state["u_rate"])
                u, velocity, _, _ = instance.motion_state(t + 1 / 60.)
                t += 1 / 60.
                if u <= instance.geometry.PREPARE_END_U + 1e-12 and abs(velocity) < 1e-9:
                    break
            self.assertLessEqual(u, instance.geometry.PREPARE_END_U + 1e-12)
            self.assertEqual(velocity, 0.)
            self.assertLessEqual(peak_joint_ratio, .999 + 1e-9)
            self.assertLessEqual(peak_joint_acceleration, 24. + 1e-8)
            self.assertLessEqual(peak_negative_tilt, cap + 1e-8)
            self.assertEqual(instance.max_acceleration, 6.)


if __name__ == "__main__":
    unittest.main()
