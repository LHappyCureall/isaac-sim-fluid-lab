"""Headless sequential A/B dosing using Isaac Sim's bundled Newton/Warp PBF."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train_target_volume_policy import configure_sdk

SPACING = .0027
ML = SPACING**3 * 1e6
BASELINE = (3., 3.)
TRAIN = (26113011, 26113012)
VALID = (26113021, 26113022)
TEST = (26113031, 26113032, 26113033)


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(g, fluid, centers):
    p = fluid.positions()
    v = fluid.state_0.particle_qd.numpy()
    pose = fluid.state_0.body_q.numpy()[fluid.tube_body].astype(float)
    if not all(np.isfinite(a).all() for a in (p, v, pose)):
        raise ValueError("Nonfinite liquid state")
    x, y, z, w = pose[3:]
    rot = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    tube = g._cavity_mask((p-pose[:3]) @ rot)
    masks = []
    for c in centers:
        delta = p-c
        masks.append(((delta[:, :2]**2).sum(axis=1) <= g.BEAKER_RADIUS**2)
                     & (delta[:, 2] >= 0) & (delta[:, 2] <= g.BEAKER_HEIGHT))
    a, b = masks
    if (a & b).any() or ((a | b) & tube).any():
        raise ValueError("Overlapping vessel masks")
    outside = ~(a | b | tube)
    spill = outside & (p[:, 2] <= g.TABLE_TOP_Z + SPACING)
    counts = {k: int(np.count_nonzero(m)) for k, m in
              zip(("A", "B", "tube", "air", "spill"), (a, b, tube, outside & ~spill, spill))}
    if sum(counts.values()) != 2880 or (p[:, 2] < g.TABLE_TOP_Z-SPACING).any():
        raise ValueError("Particle count or table boundary failed")
    return counts, pose, rot


def rank(rows):
    if not all(r["valid"] for r in rows):
        return (2, 0., 0.)
    if all(r["passed"] for r in rows):
        return (0, float(np.mean([r["action_s"] for r in rows])), 0.)
    return (1, float(np.mean([abs(e) for r in rows for e in r["errors_ml"]])),
            sum(r["peak_spill"] for r in rows))


class Experiment:
    def __init__(self, out, g):
        self.out, self.g = out, g
        self.centers = cup_centers(g)
        points, labels = g.initial_water_points(SPACING)
        self.points = points[labels == 1].copy()
        self.labels = np.ones(len(self.points), dtype=np.int32)
        assert len(self.points) == 2880
        self.tube_mesh = g.rounded_testtube_mesh()
        self.fluid = None
        self.rows = []

    def rollout(self, role, policy, seed):
        g = self.g
        rng = np.random.default_rng(seed)
        initial = (self.points + rng.uniform(-.03*SPACING, .03*SPACING, self.points.shape)).astype(np.float32)
        visc = float(.001*rng.uniform(.9, 1.1))
        motion = SplitMotion(g, policy, len(initial))
        if self.fluid is None:
            self.fluid = PourFluid(initial, self.labels, self.tube_mesh, g.closed_beaker_mesh(),
                                   motion.pose, cup_offset_xy=self.centers[1,:2]-self.centers[0,:2],
                                   spacing=SPACING, voxel=2*SPACING, substeps=4, viscosity=visc)
        f = self.fluid
        f.pose_fn = motion.pose
        f._rest["particle_q"].assign(initial)
        f._rest["particle_qd"].fill_(0.)
        f._kinematic_viscosity = visc/1000.
        f.model.mpm.viscosity.fill_(visc)
        f.reset()  # Once before A; never between the two cups.
        masses = f.model.particle_mass.numpy()
        assert np.allclose(masses, 1000*SPACING**3, rtol=2e-6, atol=0)
        counts, _, _ = measure(g, f, self.centers)
        assert counts["tube"] == 2880 and np.array_equal(f.positions(), initial)
        q_last, vel_last = motion.joints(0.), np.zeros(7)
        peak, max_v, max_acc, late = 0, 0., 0., 0
        end_frame = end_counts = None
        fname = f"{len(self.rows)+1:02d}_{role}_{seed}"
        trace = self.out / (fname + ".jsonl.gz")
        begin = time.perf_counter()
        with gzip.open(trace, "xt", encoding="utf8") as log:
            for frame in range(1, 1561):
                phase = motion.phase
                for sample in range(1, 5):
                    q = motion.joints((frame-1+sample/4)/60)
                    vel = (q-q_last)*240
                    acc = (vel-vel_last)*240
                    max_v = max(max_v, float(max(abs(vel)/g.JOINT_VELOCITY_LIMITS_RAD_S)))
                    max_acc = max(max_acc, float(max(abs(acc))))
                    if (q < g.JOINT_LOWER_LIMITS_RAD).any() or (q > g.JOINT_UPPER_LIMITS_RAD).any():
                        raise ValueError("Franka joint position limit")
                    q_last, vel_last = q, vel
                if max_v > 1.001 or max_acc > 25.01:
                    raise ValueError(f"Motion envelope: velocity ratio {max_v}, acceleration {max_acc}, {phase} frame {frame}")
                f.step_frame()
                counts, pose, rot = measure(g, f, self.centers)
                expected = motion.matrix(f.time)
                if (np.max(abs(expected[:3,3]-pose[:3])) > 2e-5
                        or np.max(abs(expected[:3,:3]-rot)) > 2e-5):
                    raise ValueError("Actual tube pose differs from joint FK")
                glass = self.tube_mesh[0] @ rot.T + pose[:3]
                if np.min(glass[:,2]) <= g.TABLE_TOP_Z:
                    raise ValueError("Tube touched the table")
                for c in self.centers:
                    low = glass[glass[:,2] <= c[2]+g.BEAKER_HEIGHT]
                    if len(low) and np.any(np.linalg.norm(low[:,:2]-c[:2], axis=1) <= g.BEAKER_RADIUS+g.BEAKER_THICKNESS):
                        raise ValueError("Tube entered the receiver envelope")
                if f.last_substeps < 4 or not np.array_equal(masses, f.model.particle_mass.numpy()):
                    raise ValueError("Mass or substep check failed")
                peak = max(peak, counts["spill"])
                if end_frame is None:
                    motion.update(f.time, counts, ML)
                else:
                    late = max(late, abs(end_counts["A"]-counts["A"]), abs(end_counts["B"]-counts["B"]))
                log.write(json.dumps([frame, phase, list(counts.values()), q.tolist(), pose.tolist(),
                                      f.last_substeps], allow_nan=False)+"\n")
                if end_frame is None and (motion.home_frames >= 12 or frame >= 1440):
                    end_counts, end_frame = counts.copy(), frame
                    if motion.home_frames < 12:
                        break
                    if not np.allclose(q, g.Q_HOME, atol=1e-7, rtol=0):
                        raise ValueError("Wrong terminal home")
                if end_frame is not None and frame-end_frame == 120:
                    break
        doses = [end_counts[k]*ML for k in ("A", "B")]
        errors = [d-t for d,t in zip(doses, TARGETS)]
        home = motion.home_frames >= 12 and end_frame <= 1440
        row = dict(id=fname, valid=True, role=role, seed=seed, reserves=list(policy),
                   initial_sha=hashlib.sha256(initial.tobytes()).hexdigest(), viscosity=visc,
                   doses_ml=doses, errors_ml=errors, peak_spill=peak, action_s=end_frame/60,
                   post_frames=frame-end_frame, max_late_particles=late, full_home=home,
                   passed=bool(home and peak <= 1 and late == 0 and max(map(abs,errors)) <= .5),
                   max_joint_speed_ratio=max_v, max_joint_accel=max_acc, events=motion.events,
                   end_partition=end_counts, wall_s=time.perf_counter()-begin, trace_sha=sha(trace))
        with (self.out/"episodes.jsonl").open("a", encoding="utf8") as journal:
            journal.write(json.dumps(row, allow_nan=False)+"\n")
        self.rows.append(row)
        save(self.out/"progress.json", dict(completed=len(self.rows), last_case=fname, utc=utc()))
        print(fname, "A/B", [round(d,4) for d in doses], "spill", peak, "action s", row["action_s"],
              "wall s", round(row["wall_s"],1), "PASS", row["passed"], flush=True)
        return row


def run(out, g, versions):
    exp = Experiment(out, g)
    paths = [Path(__file__), HERE/"split_motion.py", HERE/"dual_liquid.py",
             ROOT/"train_target_volume_policy.py", g.CACHE_FILE, Path(g.__file__),
             *[ROOT/rel for rel in g.INPUT_SHA256]]
    protocol = dict(created_utc=utc(), kind="sequential_two_cup_coarse_feedback_v1",
                    versions=versions, targets_ml=TARGETS, tolerance_ml=.5, max_spill=1,
                    deadline_s=24, home_quiet_frames=12, post_frames=120, dt_s=1/60,
                    particle_spacing_m=SPACING, particle_ml=ML, source_n=2880,
                    initial_receiver_particles=[0,0], centers=exp.centers.tolist(),
                    train_seeds=TRAIN, val_seeds=VALID, test_seeds=TEST, training_rounds=4,
                    baseline=BASELINE, update="reserve += 0.85 * mean signed error per cup; clip to [0, 16] mL",
                    validation="best training policy and baseline, validation-only selection, all feasible then time else MAE then spill",
                    trace_fields=["frame", "phase", "counts A/B/tube/air/spill", "joint_rad", "tube_xyz_xyzw", "substeps"],
                    source_sha={p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    save(out/"protocol.json", protocol)
    trained = []
    policy = BASELINE
    for round_id in range(4):
        rows = [exp.rollout(f"train{round_id}", policy, seed) for seed in TRAIN]
        trained.append((tuple(policy), rows))
        mean_error = np.mean([r["errors_ml"] for r in rows], axis=0)
        policy = tuple(float(v) for v in np.clip(np.asarray(policy)+.85*mean_error, 0., 16.))
    candidate = min(trained, key=lambda p: rank(p[1]))[0]
    val = {}
    for label, params in [("baseline", BASELINE), ("candidate", candidate)]:
        val[label] = [exp.rollout("val_"+label, params, seed) for seed in VALID]
    winner = min(val, key=lambda label: rank(val[label]))
    save(out/"frozen_policy.json", dict(utc=utc(), baseline=BASELINE, candidate=candidate, recommended=winner))
    for label, params in [("baseline", BASELINE), ("candidate", candidate)]:
        for seed in TEST:
            exp.rollout("test_"+label, params, seed)
    save(out/"summary.json", dict(complete=True, episodes=len(exp.rows), recommended=winner,
                                  candidate=candidate, finished_utc=utc()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        versions = configure_sdk()
        import numpy as np
        import mouth_pivot_lift_geometry as geometry
        from dual_liquid import PourFluid
        from split_motion import SplitMotion, TARGETS, cup_centers
        g = geometry.load_geometry(geometry.DEFAULT_CACHE_FILE, geometry.DEFAULT_CACHE_SHA256)
        run(out, g, versions)
    except BaseException:
        save(out/"failure.json", dict(utc=utc(), error=traceback.format_exc()))
        raise
