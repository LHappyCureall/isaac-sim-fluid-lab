"""Incremental live PBF for the separately owned latest-40mL GUI.

The completed upstream40 experiment is read-only. This adapter checks its
literal source/input/model fingerprints and schedules exactly one original
60Hz frame per step. Rendering and wall-clock delays never determine dose.
"""

from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid


ROOT = Path(os.environ["ISAAC_FLUID_PROJECT_ROOT"]).resolve()
RUN = "droplet_out/pour_policy_upstream40/upstream40_001"
PROTOCOL_SHA256 = "ef3f9710a81fa5ca42ead7608d8a998f0a5d05e5c702c952cba762df89a04d24"
STRATEGY_SHA256 = "15ec32f77b1a117aceff38cc8d3e6d64c48bb4c0bb33a41509bb42947e0ac93c"
AUDIT_SHA256 = "ee945db105df8a4456ccb21d0de6fd8486ba6d7f45e666ec89a862850b7b4e31"
PROFILE_SHA256 = "e3edd12c3696fd70f2abca1c960489d669a63ce82b5c4688ab9503b97055503d"
DEFAULT_SEED = 20291129
COARSE = {"prepare_fraction": 1., "dose_tilt_deg_s": 24.8,
          "return_fraction": 1., "tail_lead_s": .26,
          "stop_bias_ml": 10., "max_dose_u_accel": 6.}
SELECTED = {"enable_retry": True, "first_approach_tilt_deg": 87.1,
            "retry_approach_tilt_deg": 87.2, "coarse_dose_tilt_deg_s": 24.8,
            "coarse_retract_tilt_deg_s": 29., "coarse_retract_u_accel_cap": 3.,
            "coarse_stop_reserve_ml": 8.}
_RUNTIME = None


def _need(value, message):
    if not value:
        raise RuntimeError(message)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON token: " + value)
    return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=reject)


def _inside(relative):
    path = (ROOT / relative).resolve()
    _need(path.is_relative_to(ROOT), "A frozen input escapes the installation root")
    return path


def verify_sources():
    """Pure filesystem preflight; imports no Kit, Warp, Newton or NumPy."""
    protocol_file = _inside(RUN + "/test/protocol.json")
    _need(_sha(protocol_file) == PROTOCOL_SHA256, "The completed upstream40 protocol changed")
    protocol = _read(protocol_file)
    for field, count in (("source_sha256", 31), ("input_sha256", 10),
                         ("gui_sha256", 3), ("protected_file_sha256", 66)):
        entries = protocol.get(field)
        _need(isinstance(entries, dict) and len(entries) == count,
              "The frozen " + field + " inventory differs")
        for name, digest in entries.items():
            _need(_sha(_inside(name)) == digest, "Frozen source/input changed: " + name)
    strategy_file = _inside(RUN + "/fixed_strategy.json")
    _need(_sha(strategy_file) == STRATEGY_SHA256, "Frozen 40mL strategy changed")
    strategy = _read(strategy_file)
    _need(strategy.get("selected_profile_key") == "candidate"
          and strategy["profiles"]["candidate"] == SELECTED,
          "The GUI may load only the already validated 29deg/s reserve8 profile")
    profile_file = _inside("projects/pour_policy_upstream40/profiles_002.json")
    _need(_sha(profile_file) == PROFILE_SHA256, "Frozen explicit profiles changed")
    profile = _read(profile_file)
    _need(profile["profiles"]["candidate"] == SELECTED, "Candidate profile mismatch")
    audit_file = _inside(RUN + "/test/audit.json")
    _need(_sha(audit_file) == AUDIT_SHA256, "The independent 40mL audit changed")
    audit, summary = _read(audit_file), _read(_inside(RUN + "/test/summary.json"))
    _need(audit.get("pass") is True and audit.get("episodes_audited") == 20
          and summary.get("complete") is True and summary.get("episodes") == 20,
          "The previously completed study is not available")
    return {"protocol": protocol, "profile": profile,
            "protocol_raw_sha256": PROTOCOL_SHA256,
            "strategy_raw_sha256": STRATEGY_SHA256,
            "profile_raw_sha256": PROFILE_SHA256,
            "test_audit_raw_sha256": AUDIT_SHA256}


def _load(name, relative):
    path = _inside(relative)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(path.read_text(encoding="utf8"), str(path), "exec"), module.__dict__)
    return module


def _runtime():
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    # Existing Kit already owns extensions and process-wide cache settings.
    # Do not replace its TEMP, TMP or Warp kernel cache during GUI attachment.
    in_kit = False
    try:
        import omni.kit.app
        in_kit = bool(omni.kit.app.get_app().is_running())
    except (ImportError, AttributeError):
        pass
    if not in_kit:
        sdk = _load("upstream40_gui_sdk_setup", "train_target_volume_policy.py")
        versions = sdk.configure_sdk()
    else:
        import numpy as np
        import warp as wp
        import newton
        wp.init()
        _need(wp.get_device("cuda:0").is_cuda, "The live GUI requires the validated CUDA PBF backend")
        versions = {"numpy": np.__version__, "warp": wp.__version__,
                    "newton": newton.__version__, "device": str(wp.get_device("cuda:0"))}
    geometry_module = _load("upstream40_gui_lift_geometry", "assets/robot_testtube_pour/scripts/mouth_pivot_lift_geometry.py")
    geometry = geometry_module.load_geometry(geometry_module.DEFAULT_CACHE_FILE,
                                            geometry_module.DEFAULT_CACHE_SHA256)
    control = _load("upstream40_gui_frozen_control", "projects/pour_policy_upstream40/upstream_local_control.py")
    environment = _load("upstream40_gui_frozen_cycle_env", "projects/pour_policy_adaptive_learning/cycle_env.py")
    _RUNTIME = SimpleNamespace(geometry=geometry, control=control, environment=environment,
                               versions=versions)
    return _RUNTIME


def _safe(value):
    """JSON-safe detached view; no mutable NumPy references escape."""
    def convert(item):
        if hasattr(item, "tolist"):
            return item.tolist()
        if hasattr(item, "item"):
            return item.item()
        raise TypeError(type(item).__name__)
    return json.loads(json.dumps(value, default=convert, allow_nan=False))


class LiveSession:
    """One fluid instance, independently reset, with explicit pause ownership.

    ``step`` is a no-op unless started. ``mode=observing`` is the extra late-drop
    check after the complete action; ``action_duration_s`` never includes it.
    A failed or out-of-tolerance result is displayed and retained, not retuned.
    """

    VALIDATION_POST_FRAMES = 120

    def __init__(self, seed=DEFAULT_SEED, randomize=True, record_directory=None, *,
                 post_check_frames=VALIDATION_POST_FRAMES):
        if type(post_check_frames) is not int or post_check_frames < 0:
            raise ValueError("post_check_frames must be a nonnegative integer")
        self.post_check_frames = post_check_frames
        self.frozen = verify_sources()
        self.runtime = _runtime()
        self.geometry = self.runtime.geometry
        self.seed = self._seed(seed)
        _need(type(randomize) is bool, "randomize must be an explicit boolean")
        self.randomize = randomize
        self.record_directory = None if record_directory is None else Path(record_directory)
        self.env = None
        self._stream = None
        self._closed = False
        self._run_counter = 0
        self._factory = SimpleNamespace(__file__=str(Path(__file__).resolve()),
                                         TargetPourController=self._make_controller)
        self.env = self.runtime.environment.CycleEnv(geometry=self.geometry,
                                                     control=self._factory, spacing=.0027)
        self.reset()

    @staticmethod
    def _seed(seed):
        _need(type(seed) is int and 0 <= seed < 2**31, "Seed must be an explicit nonnegative integer")
        return seed

    def _make_controller(self, geometry, target_ml, spacing, policy):
        _need(target_ml == 40. and spacing == .0027 and policy == SELECTED,
              "The manual GUI supports only the frozen actual40mL candidate")
        control = self.runtime.control
        profile = control.CorrectionPolicy(dict(COARSE), target_ml=40., deadline_s=24.,
            profile_id=self.frozen["profile"]["profile_id"], profile_sha256=PROFILE_SHA256,
            condition_seed=self.seed, **dict(SELECTED))
        return control.TargetPourController(geometry, target_ml=40., spacing=.0027, policy=profile)

    def _record(self, kind):
        if self._stream is not None:
            item = {"type": kind, "physical_time_s": float(self.fluid.time),
                    "physical_step": int(self.fluid._frame_index), "mode": self.mode,
                    "measurement": self.metrics, "status": self.status,
                    "kinematics": self.env._current_kinematics,
                    "solver_substeps": int(self.fluid.last_substeps),
                    "peak_all_label_spilled_particles": self.env.max_all_label_spilled_particles}
            self._stream.write(json.dumps(_safe(item), separators=(",", ":"), allow_nan=False) + "\n")
            self._stream.flush()

    def reset(self, seed=None):
        _need(not self._closed, "The manual session is closed")
        verify_sources()
        if seed is not None:
            self.seed = self._seed(seed)
        if self._stream is not None:
            self._stream.write(json.dumps({"type": "session_end", "reason": "manual_reset",
                                           "report": self.report()}, allow_nan=False) + "\n")
            self._stream.close()
            self._stream = None
        self.mode, self._resume_mode = "ready", "running"
        self.error = None
        self._action_snapshot = None
        self._post_steps = 0
        self._post_max_change_ml = 0.
        self._compute_wall_s, self._action_compute_wall_s = 0., 0.
        self._minimum_substeps, self._maximum_substeps = None, 0
        self._all_finite, self._mass_unchanged, self._partition_conserved = True, True, True
        self._max_mass_drift = 0.
        self._max_below_table = 0
        self._run_counter += 1
        self.started_at_utc = datetime.now(timezone.utc).isoformat()
        self.controller, initial, self.variation = self.env._reset(40., self.seed, dict(SELECTED), self.randomize)
        self.fluid = self.env.fluid
        _need(not hasattr(self.fluid, "_pbf_graph_step"), "GUI CUDA graph dispatch is prohibited")
        positions = self.fluid.positions()
        import numpy as np
        self._reset_error = float(np.max(np.abs(positions - initial)))
        self.env._observe_actual_tube(self.controller)
        self.status = self.controller.update(0., positions, self.fluid.labels,
                                             self.fluid.state_0.particle_qd.numpy())
        self.metrics, masses = self.env._measurement(self.controller, positions)
        self._initial_masses = masses.copy()
        self._initial_mass = float(self.metrics["total_mass_kg"])
        self._labels = np.asarray(self.fluid.labels).copy()
        _need(len(self._labels) == 11625 and int(np.count_nonzero(self._labels == 1)) == 2880,
              "The exact11625/2880 frozen particle identities are required")
        _need(set(np.unique(self._labels)) == {0, 1}, "Unexpected fixed particle labels")
        self._mass_units_ok = bool(np.allclose(masses, 1000. * .0027**3, rtol=2e-6, atol=1e-12))
        _need(self._mass_units_ok and self._reset_error < 1e-7, "Invalid mass units or reset")
        self._source_count = 2880
        self._run_token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
        if self.record_directory is not None:
            self.record_directory.mkdir(parents=True, exist_ok=True)
            self.record_path = self.record_directory / (self._run_token + ".jsonl.gz")
            self._stream = gzip.open(self.record_path, "xt", encoding="utf8")
            self._stream.write(json.dumps({"type": "manual_gui_session", "seed": self.seed,
                "randomized": self.randomize, "variation": self.variation,
                "target_ml": 40., "spacing_m": .0027, "dt_s": 1/60,
                "candidate": SELECTED, "coarse": COARSE, "post_target_steps": self.post_check_frames,
                "frozen_protocol_raw_sha256": PROTOCOL_SHA256,
                "frozen_strategy_raw_sha256": STRATEGY_SHA256,
                "helper_source_sha256": _sha(__file__), "created_at_utc": self.started_at_utc,
                "not_new_training_or_heldout_test": True, "cuda_graph": False}, allow_nan=False) + "\n")
        self._record("initial_state")
        return self.report()

    def start(self):
        _need(not self._closed, "The manual session is closed")
        if self.mode == "ready":
            self.mode = "running"
        elif self.mode == "paused":
            self.mode = self._resume_mode
        return self.mode

    def pause(self):
        if self.mode in ("running", "observing"):
            self._resume_mode, self.mode = self.mode, "paused"
        return self.mode

    def _check_measurement(self, positions, velocities, masses):
        import numpy as np
        finite = bool(np.isfinite(positions).all() and np.isfinite(velocities).all())
        finite = finite and bool(np.isfinite(self.fluid.state_0.body_q.numpy()).all())
        self._all_finite = self._all_finite and finite
        self._mass_unchanged = self._mass_unchanged and bool(np.array_equal(masses, self._initial_masses))
        self._max_mass_drift = max(self._max_mass_drift, abs(self.metrics["total_mass_kg"] - self._initial_mass))
        m = self.metrics
        partition = (sum(m[k] for k in ("beaker", "tube", "airborne", "spilled")) == 11625
            and sum(m[k] for k in ("tube_to_beaker", "tube_remaining", "tube_airborne", "tube_spilled")) == 2880
            and np.array_equal(self._labels, self.fluid.labels))
        self._partition_conserved = self._partition_conserved and bool(partition)
        self._max_below_table = max(self._max_below_table, int(m["below_table"]))
        substeps = int(self.fluid.last_substeps)
        self._minimum_substeps = substeps if self._minimum_substeps is None else min(self._minimum_substeps, substeps)
        self._maximum_substeps = max(self._maximum_substeps, substeps)
        _need(finite and self._mass_unchanged and self._max_mass_drift <= 1e-12
              and partition and substeps >= 4, "Invalid finite/mass/particle partition/solver state")

    def _freeze_action(self):
        self._action_snapshot = {"metrics": _safe(self.metrics), "status": _safe(self.status),
            "physical_steps": int(self.fluid._frame_index), "physical_time_s": float(self.fluid.time),
            "compute_wall_s": self._compute_wall_s,
            "peak_all_label_spilled_particles": int(self.env.max_all_label_spilled_particles)}
        self._action_compute_wall_s = self._compute_wall_s

    def step(self):
        """Advance one original solver frame; ready/paused/complete are no-ops."""
        if self._closed or self.mode not in ("running", "observing"):
            return False
        started = time.perf_counter()
        stage = self.mode
        try:
            self.fluid.step_frame()
            positions = self.fluid.positions()
            velocities = self.fluid.state_0.particle_qd.numpy()
            self.env._observe_actual_tube(self.controller)
            self.status = self.controller.update(self.fluid.time, positions, self.fluid.labels, velocities)
            self.metrics, masses = self.env._measurement(self.controller, positions)
            self._check_measurement(positions, velocities, masses)
            self._compute_wall_s += time.perf_counter() - started
            if stage == "running":
                if self.status.get("done"):
                    self._freeze_action()
                    self.mode = "observing" if self.post_check_frames else "complete"
                elif self.fluid.time >= 24. - 1e-9:
                    self._freeze_action()
                    self.mode = "failed"
                    self.error = "The full original-home action exceeded24 physical seconds"
            else:
                self._post_steps += 1
                self._post_max_change_ml = max(self._post_max_change_ml,
                    abs(self.metrics["received_ml"] - self._action_snapshot["metrics"]["received_ml"]))
                if self._post_steps >= self.post_check_frames:
                    self.mode = "complete"
            self._record("action_frame" if stage == "running" else "post_frame")
            if self.mode in ("complete", "failed") and self._stream is not None:
                self._stream.write(json.dumps({"type": "session_end", "reason": self.mode,
                                               "report": self.report()}, allow_nan=False) + "\n")
                self._stream.close()
                self._stream = None
            return True
        except Exception as error:
            self._compute_wall_s += time.perf_counter() - started
            self.error = type(error).__name__ + ": " + str(error)
            self.mode = "failed"
            if self._stream is not None:
                self._stream.write(json.dumps({"type": "failure", "physical_time_s": float(self.fluid.time),
                    "partial_unlogged_fluid_frame_possible": True, "error": self.error,
                    "last_complete_measurement": _safe(self.metrics)}, allow_nan=False) + "\n")
                self._stream.close()
                self._stream = None
            return False

    def report(self):
        action = self._action_snapshot
        m = self.metrics if action is None else action["metrics"]
        status = self.status if action is None else action["status"]
        elapsed = None if action is None else action["physical_time_s"]
        received = float(m["received_ml"])
        home = bool(action is not None and status.get("done") is True
            and status.get("home_static") is True and status.get("stable_frames", 0) >= 12
            and status.get("source_airborne_particles") == 0 and not status.get("timed_out")
            and elapsed <= 24.)
        mass = bool(self._mass_unchanged and self._mass_units_ok and self._max_mass_drift <= 1e-12)
        valid = bool(self.error is None and self._all_finite and mass
            and self._partition_conserved and self._reset_error < 1e-7
            and self._minimum_substeps is not None and self._minimum_substeps >= 4
            and self._max_below_table == 0)
        post_complete = self.post_check_frames > 0 and self._post_steps == self.post_check_frames
        no_late = bool(post_complete and self._post_steps >= self.VALIDATION_POST_FRAMES
                       and self._post_max_change_ml == 0.)
        peak = int(self.env.max_all_label_spilled_particles)
        dose = 39.5 <= received <= 40.5
        passed = bool(valid and home and dose and peak <= 1 and no_late and self.mode == "complete")
        return _safe({"kind": "upstream40_manual_gui_live_evidence_v1", "mode": self.mode,
            "seed": self.seed, "randomized": self.randomize, "variation": self.variation,
            "target_ml": 40., "received_ml": received, "error_ml": received - 40.,
            "absolute_error_ml": abs(received - 40.), "tolerance_ml": .5,
            "physical_time_s": float(self.fluid.time), "action_duration_s": elapsed,
            "action_physical_time_s": elapsed,
            "action_physical_steps": None if action is None else action["physical_steps"],
            "physical_steps": int(self.fluid._frame_index), "physics_dt_s": 1/60,
            "post_target_steps": self.post_check_frames, "post_completed_steps": self._post_steps,
            "post_physical_seconds": self._post_steps/60,
            "post_complete": post_complete, "maximum_post_received_change_ml": self._post_max_change_ml,
            "no_late_dose_change": no_late, "dose_passed": dose,
            "full_home_within_deadline": home, "peak_all_label_spilled_particles": peak,
            "maximum_all_label_spilled_particles": peak, "spill_passed": peak <= 1,
            "valid_physics": valid, "mass_conserved": mass,
            "particle_mass_array_unchanged": self._mass_unchanged,
            "maximum_mass_drift_kg": self._max_mass_drift,
            "actual_total_mass_kg": self.metrics["total_mass_kg"],
            "all_states_finite": self._all_finite, "source_partition_conserved": self._partition_conserved,
            "max_below_table_particles": self._max_below_table,
            "minimum_substeps": self._minimum_substeps, "maximum_substeps": self._maximum_substeps,
            "reset_max_position_error_m": self._reset_error, "mass_volume_units_consistent": self._mass_units_ok,
            "feasible": passed, "success": passed, "error": self.error,
            "compute_wall_seconds": self._compute_wall_s, "action_compute_wall_seconds": self._action_compute_wall_s,
            "particle_count": len(self._labels), "source_particle_count": self._source_count,
            "particle_volume_ml": self.env.particle_volume_ml, "initial_source_ml": 56.68704,
            "latest_measurement": self.metrics, "action_status": status, "current_status": self.status,
            "motion_metrics": dict(self.env.fast_metrics), "response_events": self.controller.response_events,
            "profile": SELECTED, "coarse": COARSE,
            "frozen_strategy_raw_sha256": STRATEGY_SHA256, "frozen_profile_raw_sha256": PROFILE_SHA256,
            "frozen_protocol_raw_sha256": PROTOCOL_SHA256,
            "versions": self.runtime.versions, "cuda_graph": False,
            "not_training_or_new_holdout": True, "solver": "original_PBF_60Hz_pressure6_adaptive_min4",
            "measurement": "fixed_particle_mass_with_actual_solver_body_q_full_R_not_a_real_scale",
            "contact_force_grasp_simulated": False})

    def close(self):
        if not self._closed:
            self.pause()
            if self._stream is not None:
                self._stream.write(json.dumps({"type": "session_end", "reason": "closed",
                                               "report": self.report()}, allow_nan=False) + "\n")
                self._stream.close()
                self._stream = None
            self._closed = True
