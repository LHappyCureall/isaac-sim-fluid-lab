"""Explicit earlier coarse-stop reserve for the frozen40mL retract experiment.

The requested and measured target stays40mL. The new reserve is an explicit
coarse STOP threshold adjustment only: original prediction + bias10 + reserve
is compared with40. Neither the original six DirectPolicy parameters nor its
prediction, particles, mass, clock, fine actions or acceptance band are edited.
Reserve0 preserves the exact parent coarse action dictionary and trajectory.
"""

import hashlib
import importlib.util
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
PARENT_FILE = Path(__file__).resolve().with_name("upstream_control.py")
PARENT_SHA256 = "aee219ffef12b467a36483e87bca12a4d9c44f8528249833fea0ba1871586d84"
if hashlib.sha256(PARENT_FILE.read_bytes()).hexdigest() != PARENT_SHA256:
    raise ValueError("The gate experiment requires its frozen upstream retract ancestor")
_SPEC = importlib.util.spec_from_file_location("upstream40_gate_frozen_retract", PARENT_FILE)
upstream = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = upstream
_SPEC.loader.exec_module(upstream)

POLICY_KIND = "fixed40_explicit_coarse_stop_reserve_conditional_retry_control_v1"
PARAMETER_NAMES = upstream.PARAMETER_NAMES
FIXED_COARSE = dict(upstream.FIXED_COARSE)
COARSE_STOP_RESERVE_BOUNDS_ML = (0., 12.)
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _reserve(value):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not COARSE_STOP_RESERVE_BOUNDS_ML[0] <= value <= COARSE_STOP_RESERVE_BOUNDS_ML[1]):
        raise ValueError("Explicit coarse stop reserve must be finite in[0,12]mL")
    return float(value)


class CorrectionPolicy(upstream.CorrectionPolicy):
    name = POLICY_KIND

    def __init__(self, coarse=None, target_ml=40., enable_retry=True, deadline_s=24.,
                 first_approach_tilt_deg=87.1, retry_approach_tilt_deg=87.2,
                 coarse_dose_tilt_deg_s=24.8, coarse_retract_tilt_deg_s=30.,
                 coarse_retract_u_accel_cap=3., coarse_stop_reserve_ml=0.,
                 profile_id=None, profile_sha256=None, condition_seed=None):
        reserve = _reserve(coarse_stop_reserve_ml)
        if reserve > 0. and (coarse_retract_tilt_deg_s != 30. or coarse_retract_u_accel_cap != 3.):
            raise ValueError("A positive reserve keeps the declared gentle30deg/s acceleration3 retract")
        self.coarse_stop_reserve_ml = reserve
        super().__init__(coarse=coarse, target_ml=target_ml, enable_retry=enable_retry,
            deadline_s=deadline_s, first_approach_tilt_deg=first_approach_tilt_deg,
            retry_approach_tilt_deg=retry_approach_tilt_deg, coarse_dose_tilt_deg_s=coarse_dose_tilt_deg_s,
            coarse_retract_tilt_deg_s=coarse_retract_tilt_deg_s,
            coarse_retract_u_accel_cap=coarse_retract_u_accel_cap,
            profile_id=profile_id, profile_sha256=profile_sha256, condition_seed=condition_seed)
        self.params.update(experiment_kind=POLICY_KIND,
            only_upstream_coarse_retract_varies=False,
            upstream_retract_and_stop_reserve_experiment=True,
            coarse_dose_motion_unchanged=True, fine_motion_and_actual_target_unchanged=True,
            coarse_stop_reserve_ml=reserve, coarse_stop_reserve_units="mL",
            coarse_stop_effective_threshold_ml=40. - reserve, actual_requested_target_ml=40.,
            coarse_stop_rule="original_predicted_final_ml_plus_original_bias10_plus_declared_reserve_ge_actual40",
            original_six_coarse_policy_parameters_unchanged=True,
            actual_measurement_target_unchanged=True, actual_acceptance_target_unchanged=True,
            coarse_control_target_offset_ml=0., explicit_reserve_changes_stop_only=True,
            frozen_retract_ancestor_sha256=PARENT_SHA256,
            reserve0_preserves_parent_coarse_actions_exactly=True)


class _ExplicitReserveStopPolicy:
    """Instance-owned adapter; the frozen DirectPolicy class is never patched."""

    def __init__(self, original, actual_target_ml, reserve_ml):
        if actual_target_ml != 40.:
            raise ValueError("The actual requested target must remain40mL")
        self.original = original
        self.params = dict(original.params)
        if self.params != FIXED_COARSE:
            raise ValueError("The original six coarse parameters must remain byte-value identical")
        self.actual_target_ml = 40.
        self.reserve_ml = _reserve(reserve_ml)
        self.name = original.name

    def act(self, observation):
        if type(observation["target_ml"]) not in (int, float) or observation["target_ml"] != self.actual_target_ml:
            raise ValueError("Coarse observations may not relabel the actual40mL goal")
        original_action = self.original.act(observation)
        if self.reserve_ml == 0.:
            return original_action
        action = dict(original_action)
        action["stop"] = bool(original_action["predicted_final_ml"]
            + self.params["stop_bias_ml"] + self.reserve_ml >= self.actual_target_ml)
        return action


class TargetPourController(upstream.TargetPourController):
    def __init__(self, geometry, target_ml=40., spacing=.0027, policy=None):
        if not isinstance(policy, CorrectionPolicy):
            raise ValueError("The gate experiment requires its explicit own CorrectionPolicy")
        super().__init__(geometry, target_ml=target_ml, spacing=spacing, policy=policy)

    def reset(self, target_ml=None):
        super().reset(target_ml)
        original = self.policy.original if isinstance(self.policy, _ExplicitReserveStopPolicy) else self.policy
        self.policy = _ExplicitReserveStopPolicy(original, self.target_ml, self.profile.coarse_stop_reserve_ml)
        self.status["policy_name"] = POLICY_KIND
        return dict(self.status)

    def _metadata(self):
        output = super()._metadata()
        output.pop("upstream40_controller_source_sha256", None)
        output.update(retry_controller_source_sha256=_SOURCE_SHA256,
            only_upstream_coarse_retract_varies=False,
            upstream_retract_and_stop_reserve_experiment=True,
            coarse_dose_motion_unchanged=True, fine_motion_and_actual_target_unchanged=True,
            upstream_gate_controller_source_sha256=_SOURCE_SHA256,
            upstream_gate_ancestor_controller_source_sha256=PARENT_SHA256,
            upstream_gate_condition_seed=self.profile.condition_seed,
            coarse_stop_reserve_ml=self.profile.coarse_stop_reserve_ml,
            coarse_stop_reserve_units="mL", actual_requested_target_ml=40.,
            coarse_stop_effective_threshold_ml=40. - self.profile.coarse_stop_reserve_ml,
            explicit_reserve_changes_stop_only=True, original_six_coarse_policy_parameters_unchanged=True,
            actual_measurement_target_unchanged=True, actual_acceptance_target_unchanged=True,
            reserve0_preserves_parent_coarse_actions_exactly=True)
        return output

    def update(self, t, positions, labels, velocities=None):
        status = super().update(t, positions, labels, velocities)
        status["policy_name"] = POLICY_KIND
        self.status = status
        return dict(status)
