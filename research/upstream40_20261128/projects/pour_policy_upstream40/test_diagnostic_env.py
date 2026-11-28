"""CPU observations and artifact contracts; no fluid object or solver step."""
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
for directory in list((ROOT / "extscache").glob("omni.kit.pip_archive-*/pip_prebundle")) + [ROOT / "exts/omni.pip.compute/pip_prebundle"]:
    if directory.is_dir():
        sys.path.insert(0, str(directory))
import numpy as np
import diagnostic_env as diagnostic


class Geometry:
    TUBE_LENGTH, TUBE_RADIUS = 1., .1
    BEAKER_CENTER, BEAKER_RADIUS, BEAKER_HEIGHT = np.array([2., 0., 0.]), .3, 1.
    TABLE_TOP_Z = 0.

    @staticmethod
    def _cavity_mask(points):
        z = points[:, 2]
        radial = np.sum(points[:, :2]**2, axis=1)
        return (z >= 0.) & (z <= 1.) & np.where(z < .1, radial + (z-.1)**2 <= .1**2, radial <= .1**2)


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.array([0., 0., 0., 0., 0., 0., 1.])
        self.twist = np.zeros(6)
        self.points = np.array([[0., 0., .8], [2., 0., .5]], dtype=np.float32)
        self.velocities = np.array([[0., 0., 1.], [0., 0., 0.]], dtype=np.float32)
        self.labels = np.array([1, 0], dtype=np.int32)
        self.observer = diagnostic.ParticleObserver(Geometry(), .01)

    def sample(self, t, points=None, stage="action"):
        return self.observer.observe(t, self.points if points is None else points,
            self.velocities, self.pose, self.twist, self.labels, "coarse_fast_retract", 1., stage)

    def test_inputs_are_read_only_and_snapshots_are_independent_copies(self):
        arrays = (self.points, self.velocities, self.pose, self.twist, self.labels)
        original = [value.copy() for value in arrays]
        for value in arrays:
            value.setflags(write=False)
        record = self.sample(0.)
        for value, expected in zip(arrays, original):
            np.testing.assert_array_equal(value, expected)
        self.assertFalse(record["physics_or_particle_arrays_modified"])
        self.assertEqual(record["source_inside_cavity_particles"], 1)
        self.assertFalse(np.shares_memory(self.observer.snapshots[0][1], self.points))

    def test_fixed_identity_exit_reentry_and_all_label_spill_records(self):
        self.sample(0.)
        outside = self.points.copy(); outside[0, 2] = 1.1
        first = self.sample(1./60., outside)["events"]
        self.assertEqual(len(first), 1)
        self.assertTrue(first[0]["is_first_observed_cavity_exit"])
        self.assertTrue(first[0]["observed_above_open_mouth"])
        self.assertLess(first[0]["mouth_below_margin_m"], 0.)
        reentry = self.sample(2./60.)["events"]
        self.assertEqual(reentry[0]["event"], "observed_cavity_reentry")
        spilled = np.array([[1., 0., .005], [3., 0., .005]], dtype=np.float32)
        events = self.sample(3./60., spilled)["events"]
        self.assertEqual({event["initial_label"] for event in events if event["event"] == "first_observed_spilled"}, {0, 1})
        self.assertEqual(self.observer.peak_all, 2)
        self.assertEqual(self.observer.peak_source, 1)
        self.assertFalse(next(event for event in events if event["event"] == "observed_cavity_exit")["is_first_observed_cavity_exit"])
        self.assertFalse(any(event["event"] == "first_observed_spilled" for event in self.sample(4./60., spilled)["events"]))

    def test_duplicate_observations_do_not_create_duplicate_states_or_events(self):
        self.sample(0.)
        self.assertIsNone(self.sample(0.))
        self.assertEqual((self.observer.frames, self.observer.duplicates), (1, 1))
        with self.assertRaises(ValueError):
            self.sample(-.01)

    def test_snapshot_boundary_includes_actual_first_cycle_start_without_future_frames(self):
        self.sample(0.)
        self.sample(1./60.)
        self.observer.note_first_cycle([{"type": "response_cycle_start", "physical_time_s": 1./60.}])
        self.sample(2./60.)
        self.assertEqual([row[0] for row in self.observer.snapshots], [0., 1./60.])
        self.assertEqual(self.observer.frames, 3)

    def test_four_second_cap_does_not_hide_later_identity_events(self):
        self.sample(0.)
        self.sample(4.)
        outside = self.points.copy(); outside[0, 2] = 1.1
        record = self.sample(4. + 1./60., outside, "post")
        self.assertFalse(record["source_snapshot_captured"])
        self.assertTrue(record["events"])
        self.assertEqual(len(self.observer.snapshots), 2)

    def test_world_rotated_velocity_and_body_relative_estimate_are_distinct(self):
        self.twist[0] = .5
        self.velocities[0] = [1., 0., 1.]
        outside = self.points.copy(); outside[0, 2] = 1.1
        event = self.sample(0., outside)["events"][0]
        self.assertEqual(event["rotated_world_velocity_local_m_s"], [1., 0., 1.])
        self.assertEqual(event["body_relative_velocity_estimate_local_m_s"], [.5, 0., 1.])

    def test_full_rotation_membership_and_nonfinite_or_label_changes_are_rejected(self):
        self.sample(0.)
        self.labels = np.array([0, 1])
        with self.assertRaises(ValueError):
            self.sample(1./60.)
        self.labels = np.array([1, 0])
        self.points[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.sample(1./60.)

    def test_snapshots_keep_true_source_ids_and_float32_values(self):
        self.sample(0.)
        with tempfile.TemporaryDirectory(dir=ROOT / "_cache") as directory:
            path = Path(directory) / "source.npz"
            self.observer.save_snapshots(path)
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["source_particle_ids"], [0])
                self.assertEqual(saved["world_position_m"].dtype, np.float32)
                np.testing.assert_array_equal(saved["world_position_m"][0], self.points[:1])
            with self.assertRaises(FileExistsError):
                self.observer.save_snapshots(path)

    def test_finalization_is_idempotent_and_preserves_compressed_evidence(self):
        self.sample(0.)
        with tempfile.TemporaryDirectory(dir=ROOT / "_cache") as directory:
            env = object.__new__(diagnostic.DiagnosticCycleEnv)
            env.diagnostic_dir = Path(directory)
            env._diagnostic_id, env._diagnostic_result = "cpu_fixture", None
            env._diagnostic_observer = self.observer
            env._events_path = Path(directory) / "cpu_fixture.events.jsonl.gz"
            env._diagnostic_stream = gzip.open(env._events_path, "xt", encoding="utf8")
            env._diagnostic_stream.write(json.dumps({"type": "cpu_fixture"}) + "\n")
            env.last_controller = types.SimpleNamespace(response_events=[])
            result = env.finalize_diagnostics()
            self.assertEqual(result, env.finalize_diagnostics())
            self.assertEqual(len(result["artifacts"]), 3)
            self.assertFalse(result["summary"]["controller_or_clock_modified"])
            with gzip.open(env._events_path, "rt") as stream:
                self.assertEqual(json.loads(stream.readline())["type"], "cpu_fixture")

    def test_environment_hook_delegates_first_reads_only_and_deduplicates_same_frame(self):
        env = object.__new__(diagnostic.DiagnosticCycleEnv)
        env._diagnostic_stream, env._diagnostic_observer = io.StringIO(), self.observer
        env._diagnostic_stage = "action"
        order = []
        env.fluid = types.SimpleNamespace(time=0., labels=self.labels, tube_body=0,
            positions=lambda: (order.append("positions") or self.points),
            state_0=types.SimpleNamespace(particle_qd=types.SimpleNamespace(numpy=lambda: self.velocities),
                body_qd=types.SimpleNamespace(numpy=lambda: self.twist[None, :])))
        controller = types.SimpleNamespace(response_events=[], phase="coarse_dose", source_time=lambda t: 1.)
        with patch.object(diagnostic.parent.CycleEnv, "_observe_actual_tube",
                          side_effect=lambda c: (order.append("parent") or self.pose)):
            env._observe_actual_tube(controller)
            env._observe_actual_tube(controller)
        self.assertEqual(order, ["parent", "positions", "parent"])
        records = [json.loads(line) for line in env._diagnostic_stream.getvalue().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["controller_phase_before_update"], "coarse_dose")

    def test_record_step_keeps_parseable_jsonl_and_marks_post_update_boundary(self):
        env = object.__new__(diagnostic.DiagnosticCycleEnv)
        env._diagnostic_observer = self.observer
        env.fluid = types.SimpleNamespace(time=1./60.)
        env.last_controller = types.SimpleNamespace(response_events=[
            {"type": "response_cycle_start", "physical_time_s": 1./60.}])
        stream = io.StringIO()
        def parent_record(output, *args):
            diagnostic.parent.response.write_line(output, {"type": "fixture_parent"})
        with patch.object(diagnostic.parent.CycleEnv, "_record_step", side_effect=parent_record):
            env._record_step(stream, 1, 40., {}, {"phase": "response_approach_motion"})
        lines = stream.getvalue().splitlines()
        records = [json.loads(line) for line in lines]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[-1]["first_cycle_start_s"], 1./60.)
        self.assertEqual(records[-1]["controller_phase_after_update"], "response_approach_motion")


if __name__ == "__main__":
    unittest.main()
