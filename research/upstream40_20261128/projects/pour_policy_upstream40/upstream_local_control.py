"""New bounded local angular-retract and stop-reserve40mL experiment.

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
_SPEC = importlib.util.spec_from_file_location("upstream40_local_frozen_retract", PARENT_FILE)
upstream = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = upstream
_SPEC.loader.exec_module(upstream)

POLICY_KIND = "fixed40_local_retract_and_stop_reserve_conditional_retry_control_v1"
PARAMETER_NAMES = upstream.PARAMETER_NAMES
FIXED_COARSE = dict(upstream.FIXED_COARSE)
COARSE_STOP_RESERVE_BOUNDS_ML = (0., 12.)
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _reserve(value):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not COARSE_STOP_RESERVE_BOUNDS_ML[0] <= value <= COARSE_STOP_RESERVE_BOUNDS_ML[1]):
        raise ValueError("Explicit coarse stop reserve must be finite in[0,12]mL")
    return float(value)


REFERENCE_GATE_FILE = Path(__file__).resolve().with_name("upstream_gate_control.py")
REFERENCE_GATE_SHA256 = "8909808e0d5d211ee8abc8b9ed23e60b56c09a3911f7eb89f5a511b1c5fc7bad"
if hashlib.sha256(REFERENCE_GATE_FILE.read_bytes()).hexdigest() != REFERENCE_GATE_SHA256:
    raise ValueError("The prior completed gate source must remain frozen")


class CorrectionPolicy(upstream.CorrectionPolicy):
    name = POLICY_KIND

    def __init__(self, coarse=None, target_ml=40., enable_retry=True, deadline_s=24.,
                 first_approach_tilt_deg=87.1, retry_approach_tilt_deg=87.2,
                 coarse_dose_tilt_deg_s=24.8, coarse_retract_tilt_deg_s=30.,
                 coarse_retract_u_accel_cap=3., coarse_stop_reserve_ml=0.,
                 profile_id=None, profile_sha256=None, condition_seed=None):
        reserve = _reserve(coarse_stop_reserve_ml)
        if coarse_retract_tilt_deg_s is None:
            if reserve != 0. or coarse_retract_u_accel_cap != 6.:
                raise ValueError("Exact legacy mode requires None/6/reserve0")
        elif (type(coarse_retract_tilt_deg_s) not in (int, float)
                or not math.isfinite(coarse_retract_tilt_deg_s)
                or not 28. <= coarse_retract_tilt_deg_s <= 31.
                or type(coarse_retract_u_accel_cap) not in (int, float)
                or coarse_retract_u_accel_cap != 3.):
            raise ValueError("This new local phase restricts retract speed to[28,31]deg/s with acceleration3")
        self.coarse_stop_reserve_ml = reserve
        super().__init__(coarse=coarse, target_ml=target_ml, enable_retry=enable_retry,
            deadline_s=deadline_s, first_approach_tilt_deg=first_approach_tilt_deg,
            retry_approach_tilt_deg=retry_approach_tilt_deg, coarse_dose_tilt_deg_s=coarse_dose_tilt_deg_s,
            coarse_retract_tilt_deg_s=coarse_retract_tilt_deg_s,
            coarse_retract_u_accel_cap=coarse_retract_u_accel_cap,
            profile_id=profile_id, profile_sha256=profile_sha256, condition_seed=condition_seed)
        self.params.update(experiment_kind=POLICY_KIND,
            reference_completed_gate_source_sha256=REFERENCE_GATE_SHA256,
            local_retract_speed_bounds_deg_s=[28., 31.],
            new_local_phase_not_a_resume_or_rewrite_of_old_results=True,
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
            reference_completed_gate_source_sha256=REFERENCE_GATE_SHA256,
            local_retract_speed_bounds_deg_s=[28., 31.],
            new_local_phase_not_a_resume_or_rewrite_of_old_results=True,
            only_upstream_coarse_retract_varies=False,
            upstream_retract_and_stop_reserve_experiment=True,
            coarse_dose_motion_unchanged=True, fine_motion_and_actual_target_unchanged=True,
            upstream_local_controller_source_sha256=_SOURCE_SHA256,
            upstream_local_ancestor_controller_source_sha256=PARENT_SHA256,
            upstream_local_condition_seed=self.profile.condition_seed,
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
