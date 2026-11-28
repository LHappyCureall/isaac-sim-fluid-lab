"""40mL coarse-retract experiment on the frozen balanced40 controller.

The legacy profile delegates the exact original retract hook. A candidate
changes only that hook: a declared angular retreat cap and local nominal-clock
acceleration cap shape the continuously committed reversal. Coarse dosing,
first87.1/retry87.2, fine actions, home clock and liquid solver stay unchanged.
This module never changes particles, velocities, mass, geometry or old modules.
"""

import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PARENT_FILE = ROOT / "projects/pour_policy_balanced40/balanced_control.py"
PARENT_SHA256 = "55ded06cdacd0b196c9629816334ecfe92da99eca26fff1510366b6acffaccc1"
if hashlib.sha256(PARENT_FILE.read_bytes()).hexdigest() != PARENT_SHA256:
    raise ValueError("Upstream40 requires its frozen balanced40 ancestor")
_SPEC = importlib.util.spec_from_file_location("upstream40_frozen_balanced_control", PARENT_FILE)
balanced = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = balanced
_SPEC.loader.exec_module(balanced)

POLICY_KIND = "fixed40_upstream_coarse_retract_conditional_retry_control_v1"
PARAMETER_NAMES = balanced.PARAMETER_NAMES
FIXED_COARSE = dict(balanced.FIXED_COARSE)
FIRST_APPROACH_TILT_DEG = 87.1
RETRY_APPROACH_TILT_DEG = 87.2
COARSE_RETRACT_SPEED_BOUNDS_DEG_S = (20., 60.)
COARSE_RETRACT_U_ACCEL_BOUNDS = (2., 6.)
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _finite(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("A finite declared number is required: " + label)
    return float(value)


class CorrectionPolicy(balanced.CorrectionPolicy):
    name = POLICY_KIND

    def __init__(self, coarse=None, target_ml=40., enable_retry=True, deadline_s=24.,
                 first_approach_tilt_deg=87.1, retry_approach_tilt_deg=87.2,
                 coarse_dose_tilt_deg_s=24.8, coarse_retract_tilt_deg_s=None,
                 coarse_retract_u_accel_cap=6., profile_id=None, profile_sha256=None,
                 condition_seed=None):
        if _finite(first_approach_tilt_deg, "first angle") != FIRST_APPROACH_TILT_DEG:
            raise ValueError("Upstream40 fixes first87.1degrees")
        accel = _finite(coarse_retract_u_accel_cap, "coarse retract nominal-clock acceleration")
        low, high = COARSE_RETRACT_U_ACCEL_BOUNDS
        if not low <= accel <= high:
            raise ValueError("Coarse retract nominal-clock acceleration must lie in[2,6]")
        if coarse_retract_tilt_deg_s is None:
            if accel != 6.:
                raise ValueError("Exact legacy retraction requires None angular cap and acceleration6")
            speed, mode = None, "exact_legacy_joint_safe_retract"
        else:
            speed = _finite(coarse_retract_tilt_deg_s, "coarse retract tilt speed")
            low, high = COARSE_RETRACT_SPEED_BOUNDS_DEG_S
            if not low <= speed <= high:
                raise ValueError("Declared coarse retract tilt speed must lie in[20,60]deg/s")
            mode = "angular_capped_continuous_joint_safe_retract"
        self.coarse_retract_tilt_deg_s = speed
        self.coarse_retract_u_accel_cap = accel
        self.coarse_retract_mode = mode
        super().__init__(coarse=coarse, target_ml=target_ml, enable_retry=enable_retry,
            deadline_s=deadline_s, first_approach_tilt_deg=FIRST_APPROACH_TILT_DEG,
            retry_approach_tilt_deg=retry_approach_tilt_deg,
            coarse_dose_tilt_deg_s=coarse_dose_tilt_deg_s, profile_id=profile_id,
            profile_sha256=profile_sha256, condition_seed=condition_seed)
        self.params.update(experiment_kind=POLICY_KIND,
            only_first_angle_varies=False, only_first_approach_angle_varies=False,
            first_approach_tilt_choices_deg=[FIRST_APPROACH_TILT_DEG], first_and_retry_angles_fixed=True,
            only_upstream_coarse_retract_varies=True, coarse_retract_mode=mode,
            coarse_retract_tilt_deg_s=speed, coarse_retract_u_accel_cap=accel,
            coarse_retract_u_accel_units="nominal_path_seconds_per_physical_second_squared",
            coarse_retract_angular_speed_units="degrees_per_physical_second",
            coarse_retract_angular_cap_applies_to_negative_tilt_velocity=True,
            incoming_forward_velocity_is_braked_continuously=True,
            all_motion_speeds_fixed=False, all_other_motion_speeds_fixed=True,
            all_fine_motion_speeds_fixed=True, home_return_fraction_unchanged=1.,
            no_test_based_angle_or_strategy_selection=True,
            frozen_parent_controller_sha256=PARENT_SHA256,
            no_held_angle_wait_or_velocity_reset_at_coarse_cut=True)


class TargetPourController(balanced.TargetPourController):
    def __init__(self, geometry, target_ml=40., spacing=.0027, policy=None):
        if not isinstance(policy, CorrectionPolicy):
            raise ValueError("Upstream40 requires its explicit own CorrectionPolicy")
        super().__init__(geometry, target_ml=target_ml, spacing=spacing, policy=policy)

    def reset(self, target_ml=None):
        super().reset(target_ml)
        self.status["policy_name"] = POLICY_KIND
        return dict(self.status)

    def update(self, t, positions, labels, velocities=None):
        status = super().update(t, positions, labels, velocities)
        status["policy_name"] = POLICY_KIND
        self.status = status
        return dict(status)

    def _metadata(self):
        output = super()._metadata()
        # Parent source is ancestry, while these fields identify the actual actor.
        output.pop("balanced40_controller_source_sha256", None)
        output.pop("balanced40_condition_seed", None)
        output.update(retry_controller_source_sha256=_SOURCE_SHA256,
            upstream40_controller_source_sha256=_SOURCE_SHA256,
            upstream40_parent_controller_source_sha256=PARENT_SHA256,
            upstream40_condition_seed=self.profile.condition_seed,
            only_first_angle_varies=False, only_first_approach_angle_varies=False,
            only_upstream_coarse_retract_varies=True, fixed_first_approach_tilt_deg=87.1,
            coarse_retract_mode=self.profile.coarse_retract_mode,
            coarse_retract_tilt_deg_s=self.profile.coarse_retract_tilt_deg_s,
            coarse_retract_u_accel_cap=self.profile.coarse_retract_u_accel_cap,
            coarse_retract_u_accel_units="nominal_path_seconds_per_physical_second_squared",
            coarse_retract_angular_speed_units="degrees_per_physical_second",
            coarse_retract_angular_cap_applies_to_negative_tilt_velocity=True,
            incoming_forward_velocity_is_braked_continuously=True,
            all_motion_speeds_fixed=False, all_other_motion_speeds_fixed=True,
            all_fine_motion_speeds_fixed=True, home_return_fraction_unchanged=1.,
            no_held_angle_wait_or_velocity_reset_at_coarse_cut=True)
        return output

    def _coarse_retract_angular_evidence(self, segment):
        """Actual planned angular velocity on this committed physical frame."""
        peak_retract = peak_absolute = 0.
        for elapsed in np.linspace(0., segment[4], 9):
            source, rate, _, _ = self._evaluate(segment, segment[0] + elapsed)
            angular_rate = math.degrees(float(self.geometry.angle_derivative(source))) * rate
            peak_retract = max(peak_retract, -angular_rate)
            peak_absolute = max(peak_absolute, abs(angular_rate))
        return peak_retract, peak_absolute

    def _select_coarse_retract_acceleration(self, t, u, velocity, desired_rate, dt):
        """Local selection; never changes the inherited global acceleration cap."""
        cap = self.profile.coarse_retract_u_accel_cap
        requested = float(np.clip((desired_rate - velocity) / dt, -cap, cap))
        options = np.unique(np.r_[requested, 0., -1.5, 1.5, np.linspace(-cap, cap, 33)])
        options = sorted(options, key=lambda value: (abs(value - requested), abs(value)))
        for acceleration in options:
            if abs(acceleration) > cap + 1e-9:
                continue
            joint = self._motion_safe(u, velocity, float(acceleration), dt)
            if joint is None:
                continue
            segment = (float(t), float(u), float(velocity), float(acceleration), float(dt),
                       self.geometry.PREPARE_END_U, "C1_retract_to_78_commit")
            retract_peak, absolute_peak = self._coarse_retract_angular_evidence(segment)
            if retract_peak <= self.profile.coarse_retract_tilt_deg_s + 1e-9:
                return float(acceleration), joint, retract_peak, absolute_peak
        raise RuntimeError("No continuously joint-safe angular-capped coarse retract command exists")

    def _fast_coarse_return_command(self, t, u, velocity, dt):
        if self.profile.coarse_retract_tilt_deg_s is None:
            # Exact legacy implementation, including its original safety filter.
            return super()._fast_coarse_return_command(t, u, velocity, dt)
        if type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0.:
            raise ValueError("A positive original physical command interval is required")
        derivative = abs(math.degrees(float(self.geometry.angle_derivative(u))))
        desired = -min(1., self.profile.coarse_retract_tilt_deg_s / max(derivative, 1e-9))
        acceleration, evidence, angular_peak, absolute_peak = self._select_coarse_retract_acceleration(
            t, u, velocity, desired, dt)
        segment = (float(t), float(u), float(velocity), acceleration, float(dt),
                   self.geometry.PREPARE_END_U, "C1_retract_to_78_commit")
        self._commit(segment)
        self._last_command = {"command_goal_source": segment[5], "command_max_rate": abs(desired),
            "command_source_velocity": velocity, "command_next_source_velocity": velocity + acceleration * dt,
            "command_acceleration": acceleration, "command_horizon_s": dt,
            "planned_joint_velocity_limit_ratio": evidence[0],
            "planned_joint_acceleration_rad_s2": evidence[1],
            "planned_coarse_retract_tilt_speed_peak_deg_s": angular_peak,
            "planned_coarse_retract_absolute_tilt_speed_peak_deg_s": absolute_peak,
            "coarse_retract_local_u_accel_cap": self.profile.coarse_retract_u_accel_cap,
            "coarse_retract_requested_tilt_cap_deg_s": self.profile.coarse_retract_tilt_deg_s,
            "motion_continuity": "continuous inherited u/u_velocity; C1 committed reversal, C2 at78 anchor"}
