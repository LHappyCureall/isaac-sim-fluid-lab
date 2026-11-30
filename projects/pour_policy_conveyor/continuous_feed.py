"""Keep feeding beakers on the moving belt: pour four, refill, repeat.

The belt never stops. Two refill trips sit between three 4-cup lots.
A pour outside 9.5-10.5 mL retunes the retained-volume angle offsets and
the next fresh initial state is run until three lots in a row pass.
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
SEEDS = (301311, 301312, 301313, 301314, 301315, 301316, 301317, 301318)
TUBE_N = 2880
SPACING = 0.0027
YAW = -0.80
TRAVEL = 4.0
CYCLE = 7
LOTS = 3
POUR = tuple(cycle * CYCLE + slot for cycle in range(LOTS) for slot in range(4))
GAP = tuple(cycle * CYCLE + slot for cycle in range(LOTS - 1) for slot in (4, 5, 6))
CUPS = LOTS * CYCLE - 3
TUBE_I = CUPS
AIR_I = CUPS + 1
SPILL_I = CUPS + 2
RES_I = CUPS + 3


def labels_for():
    names = []
    lot = 0
    skip = 0
    for index in range(CUPS):
        slot = index % CYCLE
        if slot < 4:
            letter = "A" if slot % 2 == 0 else "B"
            number = lot * 2 + slot // 2 + 1
            names.append(f"{letter}{number}")
            if slot == 3:
                lot += 1
        else:
            skip += 1
            names.append(f"S{skip}")
    return tuple(names)


LABELS = labels_for()


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def reservoir_points(mouth):
    import numpy as np
    radius = 0.015
    z0 = float(mouth[2]) + 0.030
    heights = np.arange(z0, z0 + 0.125, SPACING)
    n = int(np.ceil(radius / SPACING))
    axis = np.arange(-n, n + 1) * SPACING
    grid = np.stack(np.meshgrid(axis, axis, heights, indexing="ij"), axis=-1).reshape(-1, 3)
    local = grid[np.sum(grid[:, :2] ** 2, axis=1) <= radius ** 2]
    world = local + np.array([mouth[0], mouth[1], 0.0])
    return world.astype(np.float32)


def retune(geometry, previous, row):
    import numpy as np
    from line_motion import DispenseMotion, KNOTS
    motion = DispenseMotion(geometry, previous)
    paired = [(item["tube_ml"], event["peak_deg"])
              for item, event in zip(row["dispatch"], row["events"])
              if item["dose_ml"] > 0.25 and item["tube_ml"] > 0.25]
    if len(paired) < 2:
        raise ValueError("Not enough pours to retune")
    paired.sort()
    retained, angles = np.array(paired).T
    residual = angles - np.interp(retained, motion.volumes[::-1], motion.angles[::-1])
    fitted = np.interp(KNOTS, retained, residual)
    step = np.clip(fitted - np.array(previous, dtype=float), -3.0, 3.0)
    return np.clip(np.array(previous, dtype=float) + 0.82 * step, -7.0, 15.0).tolist()


def run(out):
    import numpy as np
    import mouth_pivot_lift_geometry as geo
    from continuous_carrier import ContinuousCarrier
    from line_liquid import PourFluid
    from line_motion import PERIOD, QT, TARGET, ease, DispenseMotion
    from mouth_pivot_fast_geometry import _quaternion_xyzw

    class FeedCarrier(ContinuousCarrier):
        count = CUPS

    class FeedMotion:
        def __init__(self, geometry, offsets):
            self.g = geometry
            self.pour = DispenseMotion(geometry, offsets)
            self.home = geometry.joint_positions(0.0).copy()

        def _local(self, t):
            block = int((t + 1e-10) / PERIOD)
            origin = (block // CYCLE) * CYCLE * PERIOD
            return block, t - origin

        def yaw(self, t):
            block, local = self._local(t)
            if block not in GAP:
                return 0.0
            leave = 4 * PERIOD
            arrive = leave + TRAVEL
            depart = CYCLE * PERIOD - 5.2
            back = depart + TRAVEL
            if local < leave or local >= back:
                return 0.0
            if local < arrive:
                return YAW * ease((local - leave) / TRAVEL)
            if local < depart:
                return YAW
            return YAW * (1.0 - ease((local - depart) / TRAVEL))

        def phase(self, t):
            block, local = self._local(t)
            if block in POUR:
                return self.pour.clock(t - block * PERIOD)[1]
            if block not in GAP:
                return "home"
            leave = 4 * PERIOD
            arrive = leave + TRAVEL
            depart = CYCLE * PERIOD - 5.2
            back = depart + TRAVEL
            if local < arrive:
                return "refill_out"
            if local < depart:
                return "refill_hold"
            if local < back:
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
            matrix = self.matrix(t)
            return matrix[:3, 3], _quaternion_xyzw(matrix[:3, :3])

    g = geo.load_geometry(geo.DEFAULT_CACHE_FILE, geo.DEFAULT_CACHE_SHA256)
    frozen = json.loads(FROZEN.read_text(encoding="utf8"))["offsets"]
    belt = FeedCarrier(g.BEAKER_CENTER)
    motion = FeedMotion(g, frozen)
    sample = 4 * PERIOD + TRAVEL
    dock = motion.matrix(sample)
    mouth = dock[:3, 3] + dock[:3, :3] @ np.array([0.0, 0.0, g.TUBE_LENGTH])
    tank = reservoir_points(mouth)
    if not 3800 <= len(tank) <= 5200:
        raise ValueError(f"Refill tank has {len(tank)} particles")
    tube_points, tube_labels = g.initial_water_points(SPACING)
    tube_points = tube_points[tube_labels == 1]
    if len(tube_points) != TUBE_N:
        raise ValueError("Tube inventory is not 2,880 particles")
    points = np.concatenate((tube_points, tank), axis=0)
    particle_labels = np.concatenate((np.ones(TUBE_N, np.int32), np.full(len(tank), 2, np.int32)))
    total = len(points)
    glass, triangles = g.rounded_testtube_mesh()
    glass = np.asarray(glass)
    fluid = PourFluid(points, particle_labels, (glass, triangles), g.closed_beaker_mesh(),
                      motion.pose, conveyor=belt, viscosity=0.001, substeps=4,
                      voxel=SPACING * 2, spacing=SPACING)
    rest = points.copy()
    latched0 = np.zeros(total, dtype=bool)
    latched0[TUBE_N:] = True
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    drop_offsets = np.stack((0.0045 * np.cos(angles), 0.0045 * np.sin(angles),
                             np.full(6, 0.005)), axis=1).astype(np.float32)
    period_frames = round(PERIOD * 60)
    end_frame = CUPS * period_frames + 120
    save(out / "protocol.json", dict(
        start=utc(), seeds=SEEDS, pour_blocks=POUR, gap_blocks=GAP, cup_labels=LABELS,
        particle_count=total, tube_particles=TUBE_N, reservoir_particles=int(len(tank)),
        quantum_ml=QT, tolerance_ml=0.5, spill_limit=1, yaw_rad=YAW, lots=LOTS,
        refill_mouth=[float(v) for v in mouth], frozen_offsets=frozen,
        mode="constant_speed", speed_m_s=belt.transit_speed,
        measurement="Three 4-cup lots on a belt that does not stop, with a tube refill after each of the first two lots.",
        source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))

    def partition(positions, matrix):
        centers = fluid.state_0.body_q.numpy()[1:, :3]
        if not np.allclose(centers, belt.centers(fluid.time), rtol=0.0, atol=2e-6):
            raise ValueError("Carrier pose and conveyor disagree")
        origin, rotation = matrix[:3, 3], matrix[:3, :3]
        tube = g._cavity_mask((positions - origin) @ rotation)
        known = tube.copy()
        cups = []
        for center in centers:
            delta = positions - center
            inside = ((delta[:, 0] ** 2 + delta[:, 1] ** 2 <= g.BEAKER_RADIUS ** 2)
                      & (delta[:, 2] >= 0.0) & (delta[:, 2] <= g.BEAKER_HEIGHT))
            if np.any(inside & known):
                raise ValueError("Overlapping containers")
            known |= inside
            cups.append(int(inside.sum()))
        delta = positions - mouth
        reservoir = ((delta[:, 0] ** 2 + delta[:, 1] ** 2) <= 0.018 ** 2) & (delta[:, 2] >= 0.02) & (delta[:, 2] <= 0.18)
        if np.any(reservoir & known):
            raise ValueError("Reservoir overlaps a vessel")
        known |= reservoir
        free = ~known
        airborne = free & (positions[:, 2] > g.TABLE_TOP_Z + SPACING)
        spill = int((free & ~airborne).sum())
        if float(positions[:, 2].min()) < g.TABLE_TOP_Z - SPACING:
            raise ValueError("Particle below the table")
        counts = cups + [int(tube.sum()), int(airborne.sum()), spill, int(reservoir.sum())]
        if sum(counts) != total:
            raise ValueError("Mass partition lost particles")
        return counts

    def pin(latched, slots):
        pos = fluid.state_0.particle_q.numpy()
        vel = fluid.state_0.particle_qd.numpy()
        free_ids = np.flatnonzero(latched)
        placed = 0
        for slot in slots:
            if placed >= len(free_ids):
                break
            index = int(free_ids[placed])
            latched[index] = False
            pos[index] = slot
            vel[index] = (0.0, 0.0, -0.05)
            placed += 1
        held = np.flatnonzero(latched)
        pos[held] = rest[held]
        vel[held] = 0.0
        fluid.state_0.particle_q.assign(pos)
        fluid.state_0.particle_qd.assign(vel)
        return pos, placed

    def episode(seed, offsets, capture):
        rng = np.random.default_rng(seed)
        initial = rest.copy()
        initial[:TUBE_N] += rng.uniform(-0.03 * SPACING, 0.03 * SPACING, (TUBE_N, 3)).astype(np.float32)
        viscosity = float(rng.uniform(0.0009, 0.0011))
        motion.pour.offsets = np.array(offsets, dtype=float)
        motion.pour.events = []
        motion.pour.tip_u = g.PREPARE_END_U
        fluid.pose_fn = motion.pose
        fluid._rest["particle_q"].assign(initial)
        fluid._kinematic_viscosity = viscosity / 1000.0
        fluid.model.mpm.viscosity.fill_(viscosity)
        fluid.reset()
        latched = latched0.copy()
        pos, _ = pin(latched, ())
        counts = partition(pos, motion.matrix(0.0))
        if counts[:CUPS] != [0] * CUPS or counts[TUBE_I] != TUBE_N or counts[RES_I] != len(tank):
            raise ValueError(f"Reset left tube {counts[TUBE_I]} tank {counts[RES_I]}")
        q_prev, dq_prev = g.Q_HOME.copy(), np.zeros(7)
        vmax = amax = 0.0
        peak = gap_peak = early = cross = quiet = 0
        dispatch, refills, held = [], [], {}
        seen = set()
        released = 0
        photo = [(0, pos, fluid.state_0.body_q.numpy().copy(), q_prev.copy())] if capture else []
        started = time.perf_counter()
        ident = f"feed_{seed}"
        print(ident, "offsets", [round(v, 3) for v in offsets], flush=True)
        with gzip.open(out / f"{ident}.jsonl.gz", "xt", encoding="utf8") as log:
            for frame in range(1, end_frame + 1):
                t_pre = (frame - 1) / 60.0
                block = int((t_pre + 1e-10) / PERIOD)
                if (frame - 1) % period_frames == 0 and block in POUR:
                    motion.pour.assign_cup(block, counts[TUBE_I])
                for sub in range(1, 5):
                    q = motion.joints((frame - 1 + sub / 4) / 60.0)
                    dq = (q - q_prev) * 240.0
                    ddq = (dq - dq_prev) * 240.0
                    vmax = max(vmax, float(np.max(np.abs(dq) / g.JOINT_VELOCITY_LIMITS_RAD_S)))
                    amax = max(amax, float(np.max(np.abs(ddq))))
                    if np.any(q < g.JOINT_LOWER_LIMITS_RAD) or np.any(q > g.JOINT_UPPER_LIMITS_RAD):
                        raise ValueError("Joint travel")
                    q_prev, dq_prev = q, dq
                if vmax > 1.001 or amax > 25.01:
                    raise ValueError(f"Joint motion {vmax=} {amax=}")
                fluid.step_frame()
                t = frame / 60.0
                phase = motion.phase(t)
                cycle = block // CYCLE
                if phase == "refill_hold" and cycle not in seen:
                    seen.add(cycle)
                    refills.append(dict(cycle=int(cycle), tube_before_ml=counts[TUBE_I] * QT,
                                        tube_before_n=int(counts[TUBE_I]), spill_before=int(counts[SPILL_I]), t_s=t))
                    released = 0
                base_n = refills[-1]["tube_before_n"] if refills else counts[TUBE_I]
                in_flight = max(0, released - (counts[TUBE_I] - base_n)) if refills else 0
                hold = bool(refills) and "tube_after_ml" not in refills[-1] and phase == "refill_hold"
                need = TUBE_N - counts[TUBE_I] - in_flight
                slots = []
                if hold and need > 0 and in_flight < 18:
                    pos_now = fluid.state_0.particle_q.numpy()
                    for offset in drop_offsets:
                        if len(slots) >= need:
                            break
                        slot = mouth + offset
                        if np.min(np.linalg.norm(pos_now - slot, axis=1)) >= 0.0022:
                            slots.append(slot)
                pos, placed = pin(latched, slots)
                released += placed
                if not np.isfinite(pos).all():
                    raise ValueError("Nonfinite particles")
                matrix = motion.matrix(t)
                counts = partition(pos, matrix)
                peak = max(peak, counts[SPILL_I])
                gap_peak = max(gap_peak, max((counts[index] for index in GAP), default=0))
                speed = belt.speed(t)
                if speed <= 0 or abs(speed - belt.pitch / PERIOD) > 1e-8:
                    raise ValueError("Conveyor stopped")
                low = glass @ matrix[:3, :3].T + matrix[:3, 3]
                belt_top = belt.station[2] + g.BEAKER_HEIGHT
                clipped = low[low[:, 2] <= belt_top]
                if float(low[:, 2].min()) <= g.TABLE_TOP_Z or any(
                        len(clipped) and np.min(np.linalg.norm(clipped[:, :2] - center[:2], axis=1))
                        <= g.BEAKER_RADIUS + g.BEAKER_THICKNESS for center in belt.centers(t)):
                    raise ValueError("Tube clearance")
                for cup in POUR:
                    if block < cup and counts[cup]:
                        early = max(early, counts[cup])
                for done, amount in held.items():
                    cross = max(cross, abs(counts[done] - amount))
                home = np.max(np.abs(q - g.Q_HOME)) < 1e-7 and counts[AIR_I] == 0 and abs(motion.yaw(t)) < 1e-8
                quiet = quiet + 1 if home else 0
                if frame % period_frames == 0 and (frame // period_frames - 1) in POUR:
                    done = frame // period_frames - 1
                    held[done] = counts[done]
                    lot = done // CYCLE + 1
                    dispatch.append(dict(label=LABELS[done], lot=lot, dose_ml=counts[done] * QT,
                                         tube_ml=counts[TUBE_I] * QT, spill=counts[SPILL_I], t_s=t))
                    print(ident, LABELS[done], round(counts[done] * QT, 3), "tube", round(counts[TUBE_I] * QT, 3),
                          "spill", counts[SPILL_I], flush=True)
                if phase == "refill_back" and refills and "tube_after_ml" not in refills[-1]:
                    refills[-1]["tube_after_ml"] = counts[TUBE_I] * QT
                    refills[-1]["spill_after"] = counts[SPILL_I]
                    refills[-1]["added_ml"] = refills[-1]["tube_after_ml"] - refills[-1]["tube_before_ml"]
                    print(ident, "refill", refills[-1], flush=True)
                if capture and frame % 6 == 0:
                    photo.append((frame, pos.copy(), fluid.state_0.body_q.numpy().copy(), q.copy()))
                log.write(json.dumps([frame, phase, speed, quiet, counts[TUBE_I], counts[SPILL_I]], allow_nan=False) + "\n")
        if capture and photo:
            np.savez_compressed(out / "first_test_view.npz",
                                frames=np.array([item[0] for item in photo]),
                                particles=np.stack([item[1] for item in photo]),
                                bodies=np.stack([item[2] for item in photo]),
                                joints=np.stack([item[3] for item in photo]))
        doses = np.array([item["dose_ml"] for item in dispatch])
        good = np.abs(doses - TARGET) <= 0.5
        refills_ok = len(refills) == LOTS - 1 and all(item.get("added_ml", 0.0) > 20.0 for item in refills)
        passed = bool(len(dispatch) == len(POUR) and good.all() and peak <= 1 and gap_peak == 0
                      and early == 0 and cross == 0 and quiet >= 12 and refills_ok)
        row = dict(id=ident, seed=seed, offsets=list(map(float, offsets)), doses_ml=doses.tolist(),
                   cup_accuracy=good.tolist(), dispatch=dispatch, refills=refills, peak_spill=peak,
                   gap_peak=gap_peak, early_particles=early, after_dispatch_change_particles=cross,
                   final_quiet=quiet, home=bool(quiet >= 12), passed=passed, viscosity=viscosity,
                   max_joint_speed_ratio=vmax, max_joint_accel=amax, wall_s=time.perf_counter() - started,
                   events=motion.pour.events)
        with (out / "episodes.jsonl").open("a", encoding="utf8") as journal:
            journal.write(json.dumps(row, allow_nan=False) + "\n")
        print(ident, "pass", passed, "doses", np.round(doses, 3).tolist(), flush=True)
        return row

    offsets = list(frozen)
    history = []
    accepted = []
    for seed in SEEDS:
        if len(accepted) == 3:
            break
        capture = len(accepted) == 0
        row = episode(seed, offsets, capture)
        history.append(row)
        if row["passed"]:
            accepted.append(row)
        else:
            accepted.clear()
            offsets = retune(g, offsets, row)
            print("RETUNE", [round(v, 4) for v in offsets], flush=True)
    save(out / "summary.json", dict(complete=len(accepted) == 3, finished=utc(), passed=len(accepted),
                                    offsets=offsets, episodes=history))
    return accepted, history


def write_report(out, accepted, history):
    lines = ["# 传送带持续送杯", "",
             "传送带保持 1.875 cm/s，烧杯连续经过工位。每倒完四杯，机械臂转到带外侧补水，再回来接下一批。补水期间经过的杯子不接水。合格区间 9.5–10.5 mL。",
             ""]
    for row in history:
        lines.append(f"## 初态 {row['seed']}  合格 {row['passed']}")
        lines.append("")
        lines.append("|杯|水量 mL|倒完管内 mL|累计洒出|")
        lines.append("|---|---:|---:|---:|")
        for item in row["dispatch"]:
            lines.append(f"|{item['label']}|{item['dose_ml']:.3f}|{item['tube_ml']:.3f}|{item['spill']}|")
        lines.append("")
        for refill in row["refills"]:
            lines.append(f"第 {refill['cycle']} 次补水：{refill.get('tube_before_ml', float('nan')):.3f} mL → "
                         f"{refill.get('tube_after_ml', float('nan')):.3f} mL，加入 {refill.get('added_ml', float('nan')):.3f} mL，"
                         f"补水段洒出 {refill.get('spill_after', 0) - refill.get('spill_before', 0)}。")
        lines.append("")
    lines.append(f"连续通过 {len(accepted)} / 3 轮。")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    out = ROOT / "droplet_out/pour_policy_conveyor/feed_001"
    out.mkdir(parents=True, exist_ok=False)
    try:
        from train_target_volume_policy import configure_sdk
        configure_sdk()
        accepted, history = run(out)
        write_report(out, accepted, history)
    except BaseException:
        save(out / "failure.json", dict(error=traceback.format_exc(), utc=utc()))
        raise
