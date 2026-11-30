"""Train a continuous 10 mL conveyor with measurements from moving receivers."""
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

TRAIN = (301261, 301262, 301263)
VALID = 301271
TEST = (301281, 301282, 301283)
N = 2880
SPACING = .0027
BASE = [0., 0., 0., 0.]
LABELS = ("A1", "B1", "A2", "B2")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(g, f, motion, belt):
    p = f.positions()
    vel = f.state_0.particle_qd.numpy()
    bodies = f.state_0.body_q.numpy()
    centers = bodies[1:, :3]
    if not all(np.isfinite(a).all() for a in (p, vel, bodies)):
        raise ValueError("Nonfinite liquid or body")
    if not np.allclose(centers, belt.centers(f.time), rtol=0., atol=2e-6):
        raise ValueError("Actual carrier pose and conveyor disagree")
    m = motion.matrix(f.time)
    quat = bodies[0, 3:]
    from mouth_pivot_fast_geometry import _quaternion_xyzw
    expected = _quaternion_xyzw(m[:3,:3])
    if (np.max(abs(m[:3, 3] - bodies[0,:3])) > 2e-6
            or min(np.linalg.norm(expected-quat), np.linalg.norm(expected+quat)) > 2e-5):
        raise ValueError("Tube pose and physical collider disagree")
    tube = g._cavity_mask((p-bodies[0,:3]) @ m[:3,:3])
    known = tube.copy()
    cup_counts = []
    for c in centers:
        dp = p-c
        inside = ((dp[:, 0]**2 + dp[:, 1]**2 <= g.BEAKER_RADIUS**2)
                  & (dp[:, 2] >= 0) & (dp[:, 2] <= g.BEAKER_HEIGHT))
        if np.any(inside & known):
            raise ValueError("Overlapping containers")
        known |= inside
        cup_counts.append(int(inside.sum()))
    spill = int(((~known) & (p[:, 2] <= g.TABLE_TOP_Z + SPACING)).sum())
    counts = cup_counts + [int(tube.sum()), int((~known).sum())-spill, spill]
    if sum(counts) != N or np.min(p[:, 2]) < g.TABLE_TOP_Z-SPACING:
        raise ValueError("Mass partition or table boundary")
    return p, bodies, counts


class Line:
    def __init__(self, g, out):
        self.g, self.out = g, out
        self.belt = ContinuousCarrier(g.BEAKER_CENTER)
        points, labels = g.initial_water_points(SPACING)
        self.source = points[labels == 1]
        assert len(self.source) == N
        self.fluid = None
        self.rows = []

    def episode(self, role, seed, policy, capture=False):
        g, belt = self.g, self.belt
        motion = DispenseMotion(g, policy)
        rng = np.random.default_rng(seed)
        initial = (self.source + rng.uniform(-.03*SPACING, .03*SPACING, self.source.shape)).astype(np.float32)
        viscosity = float(rng.uniform(.0009, .0011))
        glass, triangles = g.rounded_testtube_mesh()
        if self.fluid is None:
            self.fluid = PourFluid(initial, np.ones(N, np.int32), (glass, triangles), g.closed_beaker_mesh(),
                                   motion.pose, conveyor=belt, viscosity=viscosity, substeps=4,
                                   voxel=SPACING*2, spacing=SPACING)
        f = self.fluid
        f.pose_fn = motion.pose
        f._rest["particle_q"].assign(initial)
        f._rest["particle_qd"].fill_(0.)
        f._kinematic_viscosity = viscosity/1000.
        f.model.mpm.viscosity.fill_(viscosity)
        f.reset()
        masses = f.model.particle_mass.numpy()
        if not np.allclose(masses, 1000*SPACING**3, atol=0, rtol=2e-6):
            raise ValueError("Unexpected particle masses")
        p, bodies, counts = measure(g, f, motion, belt)
        if counts != [0,0,0,0,N,0,0] or not np.array_equal(initial, p):
            raise ValueError("Unexpected reset or residual particles")
        period_frames = round(PERIOD*60)
        first_batch_frame = 2*period_frames
        action_end = 4*period_frames + round((INDEX + .2)*60)
        tracked = []
        held = np.zeros(4, dtype=int)
        max_late = peak = cross_change = upstream_peak = 0
        last_y = bodies[1:,1].copy()
        quiet = 0
        q_prev, dq_prev = g.Q_HOME.copy(), np.zeros(7)
        vmax = amax = 0.
        ident = f"{len(self.rows)+1:02d}_{role}_{seed}"
        trace = self.out / (ident+".jsonl.gz")
        photo = []
        if capture:
            photo.append((0, p, bodies, q_prev))
        start = time.perf_counter()
        with gzip.open(trace, "xt", encoding="utf8") as log:
            for frame in range(1, action_end + 121):
                if (frame-1) % period_frames == 0 and frame-1 < 4*period_frames:
                    slot = (frame-1)//period_frames
                    motion.assign_cup(slot, counts[4])
                for sub in range(1, 5):
                    q = motion.joints((frame-1+sub/4)/60)
                    dq = (q-q_prev)*240
                    ddq = (dq-dq_prev)*240
                    vmax = max(vmax, float(np.max(abs(dq)/g.JOINT_VELOCITY_LIMITS_RAD_S)))
                    amax = max(amax, float(np.max(abs(ddq))))
                    if np.any(q < g.JOINT_LOWER_LIMITS_RAD) or np.any(q > g.JOINT_UPPER_LIMITS_RAD):
                        raise ValueError("Joint travel")
                    q_prev, dq_prev = q, dq
                if vmax > 1.001 or amax > 25.01:
                    raise ValueError(f"Joint motion {vmax=} {amax=}")
                f.step_frame()
                p, bodies, counts = measure(g, f, motion, belt)
                t = frame/60
                phase = motion.clock(t)[1]
                peak = max(peak, counts[6])
                full_home = np.max(abs(q-g.Q_HOME)) < 1e-7 and counts[5] == 0
                quiet = quiet+1 if full_home else 0
                cup_idx = min((frame-1)//period_frames, 3)
                measured_speed = (bodies[1:,1]-last_y)*60
                if not np.allclose(measured_speed, belt.transit_speed, atol=1.e-5, rtol=0.):
                    raise ValueError("Cup kinematic readback is not moving at the frozen speed")
                last_y = bodies[1:,1].copy()
                upstream_peak = max(upstream_peak, max(counts[cup_idx+1:4], default=0))
                if belt.speed(t) <= 0 or abs(belt.speed(t) - PITCH/PERIOD) > 1e-8:
                    raise ValueError("Continuous line speed")
                # The cup must pass under the fill station for the entire wet stroke.
                if phase in ("tilt", "dwell", "retract"):
                    if abs(bodies[1+cup_idx,1]-belt.station[1]) > g.BEAKER_RADIUS:
                        raise ValueError("Receiver beyond the station")
                in_world = glass @ motion.matrix(t)[:3,:3].T + bodies[0,:3]
                low = in_world[in_world[:,2] <= belt.station[2]+g.BEAKER_HEIGHT]
                if np.min(in_world[:,2]) <= g.TABLE_TOP_Z or any(
                        len(low) and np.min(np.linalg.norm(low[:,:2]-c[:2], axis=1)) <= g.BEAKER_RADIUS+g.BEAKER_THICKNESS
                        for c in bodies[1:,:3]):
                    raise ValueError("Tube clearance")
                for i in range(len(tracked)):
                    cross_change = max(cross_change, abs(int(held[i])-counts[i]))
                if frame <= 4*period_frames and frame % period_frames == 0:
                    held[cup_idx] = counts[cup_idx]
                    tracked.append(dict(label=LABELS[cup_idx], dose_ml=counts[cup_idx]*QT,
                                        tube_ml=counts[4]*QT, quiet=quiet, peak_spill=peak))
                if frame == first_batch_frame:
                    first_home = quiet >= 12
                if frame == action_end:
                    end = counts.copy()
                    last_home = quiet >= 12
                if frame > action_end:
                    max_late = max(max_late, max(abs(a-b) for a,b in zip(end[:4], counts[:4])))
                if capture and frame % 6 == 0:
                    photo.append((frame, p, bodies, q))
                log.write(json.dumps([frame, phase, counts, belt.location(t)[0], quiet, f.last_substeps,
                                      q.tolist(), bodies[:, :3].tolist()], allow_nan=False)+"\n")
        if not np.array_equal(masses, f.model.particle_mass.numpy()):
            raise ValueError("Mass changed")
        if capture:
            np.savez_compressed(self.out/"first_test_view.npz", frames=[x[0] for x in photo],
                                particles=[x[1] for x in photo], bodies=[x[2] for x in photo],
                                joints=[x[3] for x in photo])
        doses = np.array(end[:4])*QT
        good = abs(doses-TARGET) <= .5
        row = dict(id=ident, role=role, seed=seed, offsets=list(policy), doses_ml=doses.tolist(),
                   cup_accuracy=good.tolist(), peak_spill=peak, late_change_particles=max_late,
                   after_dispatch_change_particles=cross_change, upstream_peak_particles=upstream_peak,
                   home=[bool(first_home),bool(last_home)], physical_batch_s=[first_batch_frame/60,
                           (action_end-first_batch_frame)/60], wall_s=time.perf_counter()-start,
                   passed=bool(good.all() and first_home and last_home and peak <= 1
                               and not (max_late or cross_change or upstream_peak) and max(first_batch_frame,action_end-first_batch_frame)<=1440),
                   events=motion.events, dispatch=tracked, trace_sha=sha(trace),
                   initial_sha=hashlib.sha256(initial.tobytes()).hexdigest(), viscosity=viscosity,
                   max_joint_speed_ratio=vmax, max_joint_accel=amax, final_partition=end)
        with (self.out/"episodes.jsonl").open("a",encoding="utf8") as journal:
            journal.write(json.dumps(row, allow_nan=False)+"\n")
        self.rows.append(row)
        print(ident, "cups mL", np.round(doses,3).tolist(), "spill",peak,"pass",row["passed"],flush=True)
        return row


def score(row):
    return (not row["passed"], float(np.mean(np.abs(np.array(row["doses_ml"])-TARGET))), row["peak_spill"])


def fit(line, previous, row):
    # Each measured outcome links the actual retained water to the applied peak angle.
    motion = DispenseMotion(line.g, previous)
    obs = [(d["tube_ml"], ev["peak_deg"]) for d,ev in zip(row["dispatch"],row["events"])
           if .25 < d["dose_ml"] and d["tube_ml"] > .25]
    if len(obs) < 2:
        raise ValueError("Insufficient distinct nonempty flow responses for calibration")
    obs.sort()
    retained, angles = np.array(obs).T
    residual = angles - np.interp(retained, motion.volumes[::-1],motion.angles[::-1])
    fitted = np.interp(KNOTS, retained, residual)
    return np.clip(previous + .82*np.clip(fitted-previous,-3.,3.), -7., 15.).tolist()


def run(out, warmup):
    g = geo.load_geometry(geo.DEFAULT_CACHE_FILE, geo.DEFAULT_CACHE_SHA256)
    line = Line(g,out)
    # Source-domain training records only. No validation or test outcome is parsed.
    prior_path = warmup / "episodes.jsonl"
    with prior_path.open(encoding="utf8") as source:
        previous = [json.loads(next(source)) for _ in range(6)]
    if [r["role"] for r in previous] != ["train"]*6 or [r["seed"] for r in previous] != list(range(301161,301167)):
        raise ValueError("Expected the six indexed training lots")
    prior = min(previous,key=score)
    sources = [Path(__file__), HERE/"continuous_carrier.py", HERE/"line_motion.py", HERE/"line_liquid.py", ROOT/"train_target_volume_policy.py",
               Path(g.__file__),g.CACHE_FILE,*[ROOT/k for k in g.INPUT_SHA256]]
    save(out/"protocol.json", dict(start=utc(), versions=versions, seed_train=TRAIN, seed_val=VALID,
         seed_test=TEST, targets=[TARGET]*4, batch_order=LABELS, pitch=PITCH, period_s=PERIOD, index_s=INDEX,
         batch_deadline_s=24, tolerance_ml=.5, spill_limit=1, initial_source_n=N, quantum_ml=QT,
         post_frames=120, schedule="three on-belt training lots from indexed training-only prior, transferred baseline and best trained on validation, freeze winner, three held-out lots",
         transfer={"seed":prior["seed"],"offsets":prior["offsets"],"training_trace_sha":prior["trace_sha"]},
         mode="constant_speed", speed_m_s=PITCH/PERIOD, alignment_s=line.belt.alignment_s,
         source_sha={str(p.relative_to(ROOT)):sha(p) for p in sources}, capture="first predetermined held-out lot"))
    baseline = prior["offsets"]
    policy = baseline.copy()
    train_rows = []
    for seed in TRAIN:
        row = line.episode("train",seed,policy)
        train_rows.append(row)
        policy = fit(line, np.array(policy), row)
    candidate = min(train_rows,key=score)["offsets"]
    val = [line.episode("val_base",VALID,baseline), line.episode("val_candidate",VALID,candidate)]
    winner = min(val,key=score)
    save(out/"frozen_policy.json",dict(frozen_utc=utc(), role=winner["role"], offsets=winner["offsets"],
                                       knots_remaining_ml=KNOTS.tolist(), baseline=baseline))
    tests = [line.episode("test",s,winner["offsets"],capture=(i==0)) for i,s in enumerate(TEST)]
    save(out/"summary.json",dict(complete=True, finished=utc(), episodes=len(line.rows),
              passing_lots=sum(r["passed"] for r in tests), test_cups_in_tolerance=sum(sum(r["cup_accuracy"]) for r in tests),
              test=tests))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--indexed-training",type=Path,required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    try:
        versions = configure_sdk()
        import numpy as np
        import mouth_pivot_lift_geometry as geo
        from line_liquid import PourFluid
        from line_motion import Carrier, DispenseMotion, INDEX, KNOTS, PERIOD, PITCH, QT, TARGET
        from continuous_carrier import ContinuousCarrier
        run(out, args.indexed_training)
    except BaseException:
        save(out/"failure.json",dict(error=traceback.format_exc(), utc=utc()))
        raise
