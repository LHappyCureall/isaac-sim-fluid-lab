"""Four 10 mL pours, a dock refill, then four more, with the belt still moving.

The frozen conveyor offsets are not retrained. After B2 the arm yaws to an
upright dock beside the belt, a metered stream refills the tube to its
original 2,880 particles, and the arm yaws back before A3 arrives.
"""
import json
import gzip
import hashlib
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

FROZEN = ROOT / "droplet_out/pour_policy_conveyor/continuous_001/frozen_policy.json"
SEEDS = (301301, 301302, 301303)
TUBE_N = 2880
SPACING = 0.0027
POUR = (0, 1, 2, 3, 7, 8, 9, 10)
GAP = (4, 5, 6)
CUPS = 11
TUBE_I = CUPS
AIR_I = CUPS + 1
SPILL_I = CUPS + 2
RES_I = CUPS + 3
LABELS = ("A1", "B1", "A2", "B2", "S1", "S2", "S3", "A3", "B3", "A4", "B4")
YAW = -0.80
TRAVEL = 4.0


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reservoir_points(mouth):
    import numpy as np
    radius = 0.012
    z0 = float(mouth[2]) + 0.028
    z1 = z0 + 0.095
    n = int(np.ceil(radius / SPACING))
    axis = np.arange(-n, n + 1) * SPACING
    heights = np.arange(z0, z1, SPACING)
    grid = np.stack(np.meshgrid(axis, axis, heights, indexing="ij"), axis=-1).reshape(-1, 3)
    keep = np.sum(grid[:, :2] ** 2, axis=1) <= radius ** 2
    local = grid[keep]
    world = local + np.array([mouth[0], mouth[1], 0.0])
    return world.astype(np.float32)


def run(out):
    import numpy as np
    import mouth_pivot_lift_geometry as geo
    from continuous_carrier import ContinuousCarrier
    from line_liquid import PourFluid
    from line_motion import PERIOD, QT, TARGET, ease
    from line_motion import DispenseMotion

    class RefillCarrier(ContinuousCarrier):
        count = CUPS

    class RefillMotion:
        def __init__(self, geometry, offsets):
            self.g = geometry
            self.pour = DispenseMotion(geometry, offsets)
            self.home = geometry.joint_positions(0.0).copy()
            self.leave = 4 * PERIOD
            self.arrive = self.leave + TRAVEL
            self.depart = 7 * PERIOD - 5.2
            self.back = self.depart + TRAVEL

        def yaw(self, t):
            if t < self.leave or t >= self.back:
                return 0.0
            if t < self.arrive:
                return YAW * ease((t - self.leave) / TRAVEL)
            if t < self.depart:
                return YAW
            return YAW * (1.0 - ease((t - self.depart) / TRAVEL))

        def phase(self, t):
            block = int((t + 1e-10) / PERIOD)
            if block in POUR:
                return self.pour.clock(t - block * PERIOD)[1]
            if t < self.arrive:
                return "refill_out"
            if t < self.depart:
                return "refill_hold"
            if t < self.back:
                return "refill_back"
            return "refill_home"

        def joints(self, t):
            block = int((t + 1e-10) / PERIOD)
            if block in POUR:
                return self.pour.joints(t - block * PERIOD)
            q = self.home.copy()
            q[0] = self.home[0] + self.yaw(t)
            return q

        def matrix(self, t):
            return self.g._hand_matrix(self.joints(t)) @ self.g._HAND_TO_TUBE

        def pose(self, t):
            from mouth_pivot_fast_geometry import _quaternion_xyzw
            matrix = self.matrix(t)
            return matrix[:3, 3], _quaternion_xyzw(matrix[:3, :3])

    g = geo.load_geometry(geo.DEFAULT_CACHE_FILE, geo.DEFAULT_CACHE_SHA256)
    offsets = json.loads(FROZEN.read_text(encoding="utf8"))["offsets"]
    belt = RefillCarrier(g.BEAKER_CENTER)
    motion = RefillMotion(g, offsets)
    dock = motion.matrix(motion.arrive)
    mouth = dock[:3, 3] + dock[:3, :3] @ np.array([0.0, 0.0, g.TUBE_LENGTH])
    tank = reservoir_points(mouth)
    if not 1900 <= len(tank) <= 2600:
        raise ValueError(f"Refill tank has {len(tank)} particles, expected about 2,100")
    tube_points, labels = g.initial_water_points(SPACING)
    tube_points = tube_points[labels == 1]
    if len(tube_points) != TUBE_N:
        raise ValueError("Tube inventory is not the frozen 2,880 particles")
    points = np.concatenate((tube_points, tank), axis=0)
    particle_labels = np.concatenate((np.ones(TUBE_N, np.int32), np.full(len(tank), 2, np.int32)))
    total = len(points)
    glass, triangles = g.rounded_testtube_mesh()
    glass = np.asarray(glass)
    motion_pose = motion.pose
    fluid = PourFluid(points, particle_labels, (glass, triangles), g.closed_beaker_mesh(),
                      motion_pose, conveyor=belt, viscosity=0.001, substeps=4,
                      voxel=SPACING * 2, spacing=SPACING)
    rest = points.copy()
    latched0 = np.zeros(total, dtype=bool)
    latched0[TUBE_N:] = True
    drop_offsets = np.array([[0, 0, 0.006], [0, 0, 0.010], [0, 0, 0.014], [0, 0, 0.018]], np.float32)

    def partition(positions, matrix):
        centers = fluid.state_0.body_q.numpy()[1:, :3]
        if not np.allclose(centers, belt.centers(fluid.time), rtol=0.0, atol=2e-6):
            raise ValueError("Carrier pose and conveyor disagree")
        origin = matrix[:3, 3]
        rotation = matrix[:3, :3]
        tube = g._cavity_mask((positions - origin) @ rotation)
        known = tube.copy()
        cups = []
        for center in centers:
            delta = positions - center
            inside = ((delta[:, 0] ** 2 + delta[:, 1] ** 2 <= g.BEAKER_RADIUS ** 2)
                      & (delta[:, 2] >= 0) & (delta[:, 2] <= g.BEAKER_HEIGHT))
            if np.any(inside & known):
                raise ValueError("Overlapping containers")
            known |= inside
            cups.append(int(inside.sum()))
        delta = positions - mouth
        reservoir = (delta[:, 0] ** 2 + delta[:, 1] ** 2 <= 0.016 ** 2) & (delta[:, 2] >= 0.02) & (delta[:, 2] <= 0.14)
        if np.any(reservoir & known):
            raise ValueError("Reservoir overlaps a vessel")
        known |= reservoir
        free = ~known
        airborne = free & (positions[:, 2] > g.TABLE_TOP_Z + SPACING)
        spill = int((free & ~airborne).sum())
        if int(positions[:, 2].min() < g.TABLE_TOP_Z - SPACING):
            raise ValueError("Particle below the table")
        counts = cups + [int(tube.sum()), int(airborne.sum()), spill, int(reservoir.sum())]
        if sum(counts) != total:
            raise ValueError("Mass partition lost particles")
        return counts

    def pin(latched, release=0):
        pos = fluid.state_0.particle_q.numpy()
        vel = fluid.state_0.particle_qd.numpy()
        if release:
            free_ids = np.flatnonzero(latched)
            if len(free_ids) < release:
                release = len(free_ids)
            chosen = free_ids[:release]
            latched[chosen] = False
            pos[chosen] = mouth + drop_offsets[:release]
            vel[chosen] = 0.0
            vel[chosen, 2] = -0.04
        held = np.flatnonzero(latched)
        pos[held] = rest[held]
        vel[held] = 0.0
        fluid.state_0.particle_q.assign(pos)
        fluid.state_0.particle_qd.assign(vel)
        return pos

    period_frames = round(PERIOD * 60)
    end_frame = CUPS * period_frames + 120
    save(out / "protocol.json", dict(
        start=utc(), seeds=SEEDS, pour_blocks=POUR, gap_blocks=GAP, cup_labels=LABELS,
        particle_count=total, tube_particles=TUBE_N, reservoir_particles=int(len(tank)),
        quantum_ml=QT, tolerance_ml=0.5, spill_limit=1, yaw_rad=YAW,
        refill_mouth=[float(v) for v in mouth], frozen_offsets=offsets,
        frozen_sha=sha(FROZEN), mode="constant_speed", speed_m_s=belt.transit_speed,
        measurement="Two 4-cup lots on a moving belt, with one tube refill between them. Particles sampled at 10 Hz.",
        source_sha=sha(Path(__file__))))

    rows = []
    for index, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        initial = rest.copy()
        initial[:TUBE_N] += rng.uniform(-0.03 * SPACING, 0.03 * SPACING, (TUBE_N, 3)).astype(np.float32)
        viscosity = float(rng.uniform(0.0009, 0.0011))
        fluid.pose_fn = motion.pose
        fluid._rest["particle_q"].assign(initial)
        fluid._kinematic_viscosity = viscosity / 1000.0
        fluid.model.mpm.viscosity.fill_(viscosity)
        fluid.reset()
        motion.pour.events = []
        motion.pour.tip_u = g.PREPARE_END_U
        latched = latched0.copy()
        pos = pin(latched)
        counts = partition(pos, motion.matrix(0.0))
        if counts[:CUPS] != [0] * CUPS or counts[TUBE_I] != TUBE_N or counts[RES_I] != len(tank):
            raise ValueError(f"Reset left {counts}")
        q_prev = g.Q_HOME.copy()
        dq_prev = np.zeros(7)
        vmax = amax = 0.0
        peak = 0
        quiet = 0
        dispatch = []
        gap_peak = 0
        early = 0
        cross = 0
        held = {}
        refill = {}
        released = 0
        photo = []
        capture = index == 0
        if capture:
            photo.append((0, pos, fluid.state_0.body_q.numpy().copy(), q_prev.copy()))
        started = time.perf_counter()
        ident = f"{index+1:02d}_refill_{seed}"
        trace = out / f"{ident}.jsonl.gz"
        with gzip.open(trace, "xt", encoding="utf8") as log:
            for frame in range(1, end_frame + 1):
                t_pre = (frame - 1) / 60
                block = int((t_pre + 1e-10) / PERIOD)
                if (frame - 1) % period_frames == 0 and block in POUR:
                    motion.pour.assign_cup(block, counts[TUBE_I])
                for sub in range(1, 5):
                    q = motion.joints((frame - 1 + sub / 4) / 60)
                    dq = (q - q_prev) * 240
                    ddq = (dq - dq_prev) * 240
                    vmax = max(vmax, float(np.max(np.abs(dq) / g.JOINT_VELOCITY_LIMITS_RAD_S)))
                    amax = max(amax, float(np.max(np.abs(ddq))))
                    if np.any(q < g.JOINT_LOWER_LIMITS_RAD) or np.any(q > g.JOINT_UPPER_LIMITS_RAD):
                        raise ValueError("Joint travel")
                    q_prev, dq_prev = q, dq
                if vmax > 1.001 or amax > 25.01:
                    raise ValueError(f"Joint motion {vmax=} {amax=}")
                fluid.step_frame()
                t = frame / 60
                phase = motion.phase(t)
                if phase == "refill_hold" and "tube_before_ml" not in refill and t >= motion.arrive:
                    refill["tube_before_ml"] = counts[TUBE_I] * QT
                    refill["tube_before_n"] = counts[TUBE_I]
                    refill["spill_before"] = counts[SPILL_I]
                    refill["t_s"] = t
                base_n = refill.get("tube_before_n", counts[TUBE_I])
                in_flight = max(0, released - (counts[TUBE_I] - base_n))
                feeding = (phase == "refill_hold" and motion.arrive + 0.4 <= t <= motion.depart - 1.0
                           and counts[TUBE_I] + in_flight < TUBE_N)
                release = 0
                if feeding:
                    pos_now = fluid.state_0.particle_q.numpy()
                    drops = mouth + drop_offsets
                    occupied = any(np.min(np.linalg.norm(pos_now - drop, axis=1)) < 0.002 for drop in drops)
                    if not occupied:
                        release = min(4, TUBE_N - counts[TUBE_I] - in_flight)
                pos = pin(latched, release)
                released += release
                if not np.isfinite(pos).all():
                    raise ValueError("Nonfinite particles after refill pin")
                matrix = motion.matrix(t)
                counts = partition(pos, matrix)
                peak = max(peak, counts[SPILL_I])
                gap_peak = max(gap_peak, max(counts[i] for i in GAP))
                speed = belt.speed(t)
                if speed <= 0 or abs(speed - belt.pitch / PERIOD) > 1e-8:
                    raise ValueError("Conveyor stopped")
                low = glass @ matrix[:3, :3].T + matrix[:3, 3]
                belt_top = belt.station[2] + g.BEAKER_HEIGHT
                clipped = low[low[:, 2] <= belt_top]
                centers = belt.centers(t)
                if float(low[:, 2].min()) <= g.TABLE_TOP_Z or any(
                        len(clipped) and np.min(np.linalg.norm(clipped[:, :2] - center[:2], axis=1))
                        <= g.BEAKER_RADIUS + g.BEAKER_THICKNESS for center in centers):
                    raise ValueError("Tube clearance")
                for cup in range(CUPS):
                    if cup in GAP:
                        continue
                    if cup in POUR and block < cup and counts[cup]:
                        early = max(early, counts[cup])
                for done, amount in list(held.items()):
                    cross = max(cross, abs(counts[done] - amount))
                full_home = np.max(np.abs(q - g.Q_HOME)) < 1e-7 and counts[AIR_I] == 0 and abs(motion.yaw(t)) < 1e-8
                quiet = quiet + 1 if full_home else 0
                if frame % period_frames == 0 and (frame // period_frames - 1) in POUR:
                    done = frame // period_frames - 1
                    held[done] = counts[done]
                    dispatch.append(dict(label=LABELS[done], lot="before" if done < 4 else "after",
                                         dose_ml=counts[done] * QT, tube_ml=counts[TUBE_I] * QT,
                                         spill=counts[SPILL_I], t_s=t))
                    print(ident, LABELS[done], round(counts[done] * QT, 3), "tube", round(counts[TUBE_I] * QT, 3),
                          "spill", counts[SPILL_I], flush=True)
                if phase == "refill_back" and "tube_after_ml" not in refill:
                    refill["tube_after_ml"] = counts[TUBE_I] * QT
                    refill["spill_after"] = counts[SPILL_I]
                    refill["added_ml"] = refill["tube_after_ml"] - refill["tube_before_ml"]
                if capture and frame % 6 == 0:
                    photo.append((frame, pos.copy(), fluid.state_0.body_q.numpy().copy(), q.copy()))
                log.write(json.dumps([frame, phase, counts, speed, quiet], allow_nan=False) + "\n")
        if capture:
            np.savez_compressed(out / "first_test_view.npz",
                                frames=np.array([item[0] for item in photo]),
                                particles=np.stack([item[1] for item in photo]),
                                bodies=np.stack([item[2] for item in photo]),
                                joints=np.stack([item[3] for item in photo]))
        before = [item for item in dispatch if item["lot"] == "before"]
        after = [item for item in dispatch if item["lot"] == "after"]
        doses = np.array([item["dose_ml"] for item in dispatch])
        good = np.abs(doses - TARGET) <= 0.5
        refilled = refill.get("added_ml", 0.0) > 20.0 and refill.get("tube_after_ml", 0.0) > refill.get("tube_before_ml", 0.0)
        passed = bool(good.all() and len(dispatch) == 8 and peak <= 1 and gap_peak == 0
                      and early == 0 and cross == 0 and quiet >= 12 and refilled
                      and vmax <= 1.001 and amax <= 25.01)
        row = dict(id=ident, seed=seed, doses_ml=doses.tolist(), cup_accuracy=good.tolist(),
                   before=before, after=after, refill=refill, peak_spill=peak, gap_peak=gap_peak,
                   early_particles=early, after_dispatch_change_particles=cross, final_quiet=quiet,
                   home=bool(quiet >= 12), passed=passed, viscosity=viscosity,
                   max_joint_speed_ratio=vmax, max_joint_accel=amax,
                   wall_s=time.perf_counter() - started, final_counts=counts,
                   events=motion.pour.events)
        with (out / "episodes.jsonl").open("a", encoding="utf8") as journal:
            journal.write(json.dumps(row, allow_nan=False) + "\n")
        rows.append(row)
        print(ident, "pass", passed, "doses", np.round(doses, 3).tolist(), "refill", refill, flush=True)
    save(out / "summary.json", dict(complete=True, finished=utc(), passed=sum(row["passed"] for row in rows),
                                    episodes=rows))
    return rows


def write_report(out, rows):
    lines = ["# 传送带连续分装 · 四杯后补水", "",
             "传送带保持 1.875 cm/s。每轮先倒 A1、B1、A2、B2，机械臂转到带外侧的补水工位加水，再回来倒 A3、B3、A4、B4。S1–S3 在补水期间经过工位，不接水。合格区间 9.5–10.5 mL。",
             ""]
    for row in rows:
        lines.append(f"## 初态 {row['seed']}")
        lines.append("")
        lines.append("|次序|水量 mL|管内剩余 mL|累计洒出粒子|")
        lines.append("|---|---:|---:|---:|")
        for item in row["before"] + row["after"]:
            lines.append(f"|{item['label']}|{item['dose_ml']:.3f}|{item['tube_ml']:.3f}|{item['spill']}|")
        refill = row["refill"]
        lines.append("")
        lines.append(f"补水前管内 {refill.get('tube_before_ml', float('nan')):.3f} mL，补水后 {refill.get('tube_after_ml', float('nan')):.3f} mL，"
                     f"加入 {refill.get('added_ml', float('nan')):.3f} mL。补水段洒出粒子 {refill.get('spill_after', 0) - refill.get('spill_before', 0)}。"
                     f"全程峰值洒出 {row['peak_spill']}，过站空杯峰值 {row['gap_peak']}。"
                     f"八杯都在 9.5–10.5 mL 内：{all(row['cup_accuracy'])}。")
        lines.append("")
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    out = ROOT / "droplet_out/pour_policy_conveyor/refill_001"
    out.mkdir(parents=True, exist_ok=False)
    try:
        from train_target_volume_policy import configure_sdk
        configure_sdk()
        rows = run(out)
        write_report(out, rows)
    except BaseException:
        save(out / "failure.json", dict(error=traceback.format_exc(), utc=utc()))
        raise
