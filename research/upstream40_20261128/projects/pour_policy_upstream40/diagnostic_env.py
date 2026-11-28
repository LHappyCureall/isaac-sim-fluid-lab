"""Read-only particle-identity observations on the frozen live cycle collector.

Observed 60Hz membership changes are not continuous collision certificates.
Full source histories stop at the first correction-cycle start or four seconds;
compact identity events continue through action and post observation.
"""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PARENT_FILE = ROOT / "projects/pour_policy_adaptive_learning/cycle_env.py"
PARENT_SHA = "fdf97bcb9480d680a9fae539d55efae93c2d1331fe89303dfd2bd0e89a7227c7"
if hashlib.sha256(PARENT_FILE.read_bytes()).hexdigest() != PARENT_SHA:
    raise ValueError("The diagnostic requires the unchanged cycle collector")
spec = importlib.util.spec_from_file_location("upstream40_readonly_cycle_parent", PARENT_FILE)
parent = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = parent
spec.loader.exec_module(parent)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rotation_xyzw(pose):
    q = np.asarray(pose, dtype=float)[3:]
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid observed collider quaternion")
    x, y, z, w = q / norm
    return np.array(((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                     (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                     (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))))


class ParticleObserver:
    """CPU-only copied observations; never holds writable solver arrays."""

    def __init__(self, geometry, spacing, snapshot_limit_s=4.):
        self.g, self.spacing = geometry, float(spacing)
        self.limit = float(snapshot_limit_s)
        if not 0 < self.limit <= 4.:
            raise ValueError("The local source-history cap must be within four seconds")
        self.labels = self.ids = self.previous = None
        self.first_cycle_start = None
        self.snapshots = []
        self.frames = self.duplicates = self.event_count = 0
        self.peak_all = self.peak_source = 0
        self.first_exit_times = {}
        self.first_spill_ids = []

    def note_first_cycle(self, events):
        starts = [event["physical_time_s"] for event in events if event["type"] == "response_cycle_start"]
        if starts:
            first = float(min(starts))
            if self.first_cycle_start is not None and first != self.first_cycle_start:
                raise ValueError("The recorded first correction boundary changed")
            self.first_cycle_start = first

    def observe(self, t, points, velocities, pose, twist, labels, phase, source_time, stage):
        t = float(t)
        if self.previous is not None and t <= self.previous["time"]:
            if abs(t - self.previous["time"]) > 1e-10:
                raise ValueError("Diagnostic physical clock moved backwards")
            self.duplicates += 1
            return None
        points, velocities = np.asarray(points, dtype=float), np.asarray(velocities, dtype=float)
        pose, twist, labels = np.asarray(pose, dtype=float), np.asarray(twist, dtype=float), np.asarray(labels)
        if (points.ndim != 2 or points.shape[1] != 3 or velocities.shape != points.shape
                or pose.shape != (7,) or twist.shape != (6,)
                or labels.shape != (len(points),) or not np.isfinite(points).all()
                or not np.isfinite(velocities).all() or not np.isfinite(pose).all() or not np.isfinite(twist).all()):
            raise ValueError("Invalid read-only particle/collider observation")
        if self.labels is None:
            self.labels = labels.copy()
            self.ids = np.flatnonzero(labels == 1).astype(np.int32)
            self.seen_exit = np.zeros(len(points), dtype=bool)
            self.seen_spill = np.zeros(len(points), dtype=bool)
        elif not np.array_equal(labels, self.labels):
            raise ValueError("Initial particle identity labels changed")
        g, R = self.g, rotation_xyzw(pose)
        local = (points - pose[:3]) @ R
        cavity = g._cavity_mask(local)
        delta = points - np.asarray(g.BEAKER_CENTER)
        beaker = ((np.sum(delta[:, :2]**2, axis=1) <= g.BEAKER_RADIUS**2)
                  & (delta[:, 2] >= 0) & (delta[:, 2] <= g.BEAKER_HEIGHT))
        if np.any(cavity & beaker):
            raise ValueError("Observed physical memberships overlap")
        free = ~(cavity | beaker)
        spilled = free & (points[:, 2] <= g.TABLE_TOP_Z + self.spacing)
        source = labels == 1
        outside = source & ~cavity
        previous = self.previous
        exits = outside if previous is None else outside & previous["inside"]
        reentries = np.zeros(len(points), dtype=bool) if previous is None else source & cavity & ~previous["inside"]
        events = []
        groups = (("observed_cavity_exit", exits), ("observed_cavity_reentry", reentries),
                  ("first_observed_spilled", spilled & ~self.seen_spill))
        for kind, mask in groups:
            for index in np.flatnonzero(mask):
                p, v = local[index], velocities[index]
                radius = float(np.linalg.norm(p[:2]))
                cap_radius = float(np.linalg.norm(p - [0., 0., g.TUBE_RADIUS]))
                relative = v - twist[:3] - np.cross(twist[3:], points[index] - pose[:3])
                first_exit = kind == "observed_cavity_exit" and not self.seen_exit[index]
                if first_exit:
                    self.first_exit_times[int(index)] = t
                event = {"event": kind, "particle_id": int(index), "initial_label": int(labels[index]),
                    "is_first_observed_cavity_exit": bool(first_exit),
                    "world_position_m": points[index].tolist(), "world_velocity_m_s": v.tolist(),
                    "tube_local_position_m": p.tolist(), "rotated_world_velocity_local_m_s": (v @ R).tolist(),
                    "body_relative_velocity_estimate_local_m_s": (relative @ R).tolist(),
                    "mouth_below_margin_m": float(g.TUBE_LENGTH - p[2]),
                    "radial_inner_margin_m": float(g.TUBE_RADIUS - radius),
                    "cylindrical_wall_margin_applicable": bool(g.TUBE_RADIUS <= p[2] <= g.TUBE_LENGTH),
                    "rounded_cap_inner_margin_m": float(g.TUBE_RADIUS - cap_radius),
                    "rounded_cap_margin_applicable": bool(p[2] < g.TUBE_RADIUS),
                    "observed_above_open_mouth": bool(p[2] > g.TUBE_LENGTH),
                    "inside_beaker": bool(beaker[index]), "first_observed_exit_time_s": self.first_exit_times.get(int(index)),
                    "previous_observation_time_s": None if previous is None else previous["time"],
                    "previous_world_position_m": None if previous is None else previous["points"][index].tolist(),
                    "previous_tube_local_position_m": None if previous is None else previous["local"][index].tolist()}
                events.append(event)
                if kind == "first_observed_spilled":
                    self.first_spill_ids.append({"particle_id": int(index), "initial_label": int(labels[index]), "time_s": t})
        self.seen_exit |= outside
        self.seen_spill |= spilled
        all_count, source_count = int(np.count_nonzero(spilled)), int(np.count_nonzero(spilled & source))
        self.peak_all, self.peak_source = max(self.peak_all, all_count), max(self.peak_source, source_count)
        cutoff = min(self.limit, self.first_cycle_start) if self.first_cycle_start is not None else self.limit
        capture = t <= cutoff
        if capture:
            self.snapshots.append((t, points[self.ids].astype(np.float32, copy=True),
                velocities[self.ids].astype(np.float32, copy=True), pose.astype(np.float32, copy=True), R.copy()))
        record = {"type": "upstream_read_only_particle_observation", "physical_time_s": t,
            "stage": stage, "controller_phase_before_update": str(phase), "source_time": float(source_time),
            "actual_tube_pose_xyzw": pose.tolist(), "actual_tube_rotation_world_from_local": R.tolist(),
            "reported_body_qd_linear_angular": twist.tolist(),
            "body_qd_basis": "reported_last_prescribed_substep_linear_xyz_angular_xyz_not_continuous_twist_certificate",
            "current_all_label_spilled_particles": all_count, "current_source_label_spilled_particles": source_count,
            "current_source_airborne_particles": int(np.count_nonzero(source & free & ~spilled)),
            "source_inside_cavity_particles": int(np.count_nonzero(source & cavity)),
            "peak_all_label_spilled_particles": self.peak_all, "events": events,
            "source_snapshot_captured": capture, "initial_source_particles": len(self.ids),
            "physics_or_particle_arrays_modified": False,
            "observation_is_not_a_continuous_boundary_crossing_certificate": True}
        self.previous = {"time": t, "points": points.copy(), "local": local.copy(), "inside": cavity.copy()}
        self.frames += 1
        self.event_count += len(events)
        return record

    def save_snapshots(self, path):
        if not self.snapshots:
            raise ValueError("No actually observed source histories to save")
        rows = self.snapshots
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, physical_time_s=np.asarray([r[0] for r in rows]),
                source_particle_ids=self.ids, initial_source_labels=self.labels[self.ids],
                world_position_m=np.stack([r[1] for r in rows]), world_velocity_m_s=np.stack([r[2] for r in rows]),
                actual_tube_pose_xyzw=np.stack([r[3] for r in rows]), actual_tube_rotation=np.stack([r[4] for r in rows]))


class DiagnosticCycleEnv(parent.CycleEnv):
    def __init__(self, *, diagnostic_output_dir, snapshot_limit_s=4., **kwargs):
        self.diagnostic_dir = Path(diagnostic_output_dir).resolve()
        self.diagnostic_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_limit_s = float(snapshot_limit_s)
        self._diagnostic_stream = self._diagnostic_observer = self._diagnostic_result = None
        self._diagnostic_stage = "action"
        super().__init__(**kwargs)

    def _reset(self, *args, **kwargs):
        self._diagnostic_observer = None
        result = super()._reset(*args, **kwargs)
        self._diagnostic_observer = ParticleObserver(self.geometry, self.spacing, self.snapshot_limit_s)
        return result

    def _note_cycle(self, controller):
        if self._diagnostic_observer is not None:
            self._diagnostic_observer.note_first_cycle(getattr(controller, "response_events", []))

    def _observe_actual_tube(self, controller):
        pose = super()._observe_actual_tube(controller)
        observer = self._diagnostic_observer
        if observer is None or self._diagnostic_stream is None:
            return pose
        self._note_cycle(controller)
        t = float(self.fluid.time)
        if observer.previous is not None and abs(t-observer.previous["time"]) <= 1e-10:
            observer.duplicates += 1
            return pose
        record = observer.observe(t, self.fluid.positions(), self.fluid.state_0.particle_qd.numpy(), pose,
            self.fluid.state_0.body_qd.numpy()[self.fluid.tube_body], self.fluid.labels,
            getattr(controller, "phase", "unavailable"), controller.source_time(t), self._diagnostic_stage)
        if record is not None:
            self._diagnostic_stream.write(json.dumps(record, allow_nan=False) + "\n")
        return pose

    def _record_step(self, stream, step, target_ml, metrics, status):
        super()._record_step(stream, step, target_ml, metrics, status)
        self._note_cycle(self.last_controller)
        parent.response.write_line(stream, {"type": "upstream_read_only_diagnostic_step", "step": step,
            "physical_time_s": float(self.fluid.time), "controller_phase_after_update": status["phase"],
            "observer_source_sha256": sha(__file__), "diagnostic_frames": self._diagnostic_observer.frames,
            "first_cycle_start_s": self._diagnostic_observer.first_cycle_start,
            "physics_or_particle_arrays_modified": False})

    def run_episode(self, *args, record_path=None, **kwargs):
        if record_path is None or self._diagnostic_stream is not None:
            raise ValueError("Use one explicit new action trace and finalize diagnostics before another episode")
        self._diagnostic_id = Path(record_path).name.removesuffix(".steps.jsonl.gz")
        self._events_path = self.diagnostic_dir / (self._diagnostic_id + ".events.jsonl.gz")
        self._diagnostic_stream = gzip.open(self._events_path, "xt", encoding="utf8")
        self._diagnostic_stage = "action"
        self._diagnostic_stream.write(json.dumps({"type": "upstream_read_only_diagnostic_header",
            "source_sha256": sha(__file__), "parent_source_sha256": PARENT_SHA,
            "observation_hz": 60, "snapshot_limit_s": self.snapshot_limit_s,
            "snapshot_boundary": "first_response_cycle_start_inclusive_or_limit",
            "not_a_continuous_collision_certificate": True}) + "\n")
        return super().run_episode(*args, record_path=record_path, **kwargs)

    def post_observe(self, *args, **kwargs):
        self._diagnostic_stage = "post"
        return super().post_observe(*args, **kwargs)

    def finalize_diagnostics(self):
        """Call after the real two-second post, including in a runner's finally block."""
        if self._diagnostic_result is not None:
            return json.loads(json.dumps(self._diagnostic_result))
        if self._diagnostic_stream is None or self._diagnostic_observer is None:
            raise ValueError("No started diagnostic episode to finalize")
        self._note_cycle(self.last_controller)
        self._diagnostic_stream.close()
        self._diagnostic_stream = None
        observer = self._diagnostic_observer
        snapshots = self.diagnostic_dir / (self._diagnostic_id + ".source_prefix.npz")
        observer.save_snapshots(snapshots)
        summary = {"kind": "upstream40_read_only_particle_identity_diagnostics_v1", "complete": True,
            "completion_scope": "diagnostic_files_finalized_not_task_success",
            "observer_source_sha256": sha(__file__), "parent_source_sha256": PARENT_SHA,
            "observed_frames": observer.frames, "duplicate_same_time_calls_not_resampled": observer.duplicates,
            "events": observer.event_count, "source_particles": len(observer.ids),
            "snapshot_frames": len(observer.snapshots), "snapshot_start_s": observer.snapshots[0][0],
            "snapshot_end_s": observer.snapshots[-1][0], "first_cycle_start_s": observer.first_cycle_start,
            "snapshot_limit_s": observer.limit, "last_actual_observation_s": observer.previous["time"],
            "first_spilled_identities": observer.first_spill_ids,
            "maximum_all_label_spilled_particles": observer.peak_all,
            "maximum_source_label_spilled_particles": observer.peak_source,
            "physics_or_particle_arrays_modified": False, "controller_or_clock_modified": False,
            "limitations": ["60Hz first-observed membership changes do not establish exact continuous exit times.",
                "Source histories stop at the first correction start or four seconds; later events may lack a full saved trajectory.",
                "Rotated world velocity and body-relative estimate differ; body_qd is the reported last substep, not a continuous-motion certificate."]}
        summary_path = self.diagnostic_dir / (self._diagnostic_id + ".summary.json")
        with summary_path.open("x", encoding="utf8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
        self._diagnostic_result = {"summary": summary, "artifacts": {p.name: sha(p)
            for p in (self._events_path, snapshots, summary_path)}}
        return json.loads(json.dumps(self._diagnostic_result))
