"""Stay over the station. Straighten to the ready angle, refill, pour the next cup.

The arm does not travel back to the far home pose between beakers, and it
does not leave the line to refill. Every cup that arrives is poured.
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
sys.path.insert(0, str(ROOT / "projects/pour_policy_conveyor"))
sys.path.insert(0, str(HERE))

FROZEN = ROOT / "results/dispensing_20261130/continuous_policy.json"
SEEDS = (301321, 301322, 301323, 301324, 301325, 301326)
TUBE_N = 2880
TUBE_HOLD = 2700
SPACING = 0.0027
N_CUPS = 8
LABELS = tuple(f"{'A' if i % 2 == 0 else 'B'}{i // 2 + 1}" for i in range(N_CUPS))


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def retune(geometry, previous, row):
    import numpy as np
    from line_motion import DispenseMotion, KNOTS
    motion = DispenseMotion(geometry, previous)
    paired = [(item["tube_ml"], event["peak_deg"])
              for item, event in zip(row["dispatch"], row["events"])
              if item["dose_ml"] > 0.25 and item["tube_ml"] > 0.25]
    if len(paired) < 2:
        return list(previous)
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
    from line_motion import PERIOD, INDEX, APPROACH, TIP, DWELL, RETRACT, QT, TARGET, ease
    from line_motion import DispenseMotion
    from mouth_pivot_fast_geometry import _quaternion_xyzw

    wet_start = INDEX + APPROACH
    wet_end = wet_start + TIP + DWELL + RETRACT

    class HoldCarrier(ContinuousCarrier):
        count = N_CUPS

    class HoldMotion:
        def __init__(self, geometry, offsets):
            self.g = geometry
            self.pour = DispenseMotion(geometry, offsets)
            self.ready = geometry.PREPARE_END_U

        def clock(self, t):
            block = int((t + 1e-10) / PERIOD)
            if block >= N_CUPS:
                return self.ready, "ready"
            x = t - block * PERIOD
            if block == 0 and x < INDEX:
                return 0.0, "index"
            if block == 0 and x < wet_start:
                return self.ready * (x - INDEX) / APPROACH, "prepare"
            if x < wet_start or x >= wet_end:
                return self.ready, "ready"
            x -= wet_start
            delta = self.pour.tip_u - self.ready
            if x < TIP:
                return self.ready + delta * ease(x / TIP), "tilt"
            x -= TIP
            if x < DWELL:
                return self.pour.tip_u, "dwell"
            x -= DWELL
            return self.pour.tip_u - delta * ease(x / RETRACT), "retract"

        def joints(self, t):
            return self.g.joint_positions(self.clock(t)[0])

        def matrix(self, t):
            return self.g.tube_matrix(self.clock(t)[0])

        def pose(self, t):
            matrix = self.matrix(t)
            return matrix[:3, 3], _quaternion_xyzw(matrix[:3, :3])

    g = geo.load_geometry(geo.DEFAULT_CACHE_FILE, geo.DEFAULT_CACHE_SHA256)
    frozen = json.loads(FROZEN.read_text(encoding="utf8"))["offsets"]
    belt = HoldCarrier(g.BEAKER_CENTER)
    motion = HoldMotion(g, frozen)
    ready = g.tube_matrix(g.PREPARE_END_U)
    tube_points, tube_labels = g.initial_water_points(SPACING)
    tube_points = tube_points[tube_labels == 1].astype(np.float32)
    if len(tube_points) != TUBE_N:
        raise ValueError("Tube inventory is not 2,880 particles")
    mouth = ready[:3, 3] + ready[:3, :3] @ np.array([0.0, 0.0, g.TUBE_LENGTH])
    tank_center = mouth + np.array([-0.22, -0.28, 0.16])
    radius, tank_height = 0.016, 0.13
    heights = np.arange(0.0, tank_height, SPACING)
    n = int(np.ceil(radius / SPACING))
    axis = np.arange(-n, n + 1) * SPACING
    grid = np.stack(np.meshgrid(axis, axis, heights, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[np.sum(grid[:, :2] ** 2, axis=1) <= radius ** 2]
    grid[:, 0] += tank_center[0]
    grid[:, 1] += tank_center[1]
    grid[:, 2] += tank_center[2]
    tank = grid.astype(np.float32)
    if not 4500 <= len(tank) <= 6500:
        raise ValueError(f"Top-up tank has {len(tank)} particles")
    points = np.concatenate((tube_points, tank), axis=0)
    labels = np.concatenate((np.ones(TUBE_N, np.int32), np.full(len(tank), 2, np.int32)))
    total = len(points)
    glass, triangles = g.rounded_testtube_mesh()
    glass = np.asarray(glass)
    fluid = PourFluid(points, labels, (glass, triangles), g.closed_beaker_mesh(),
                      motion.pose, conveyor=belt, viscosity=0.001, substeps=4,
                      voxel=SPACING * 2, spacing=SPACING)
    rest = points.copy()
    latched0 = np.zeros(total, dtype=bool)
    latched0[TUBE_N:] = True
    period_frames = round(PERIOD * 60)
    end_frame = N_CUPS * period_frames + 120
    save(out / "protocol.json", dict(
        start=utc(), seeds=list(SEEDS), cup_labels=LABELS, particle_count=total,
        tube_particles=TUBE_N, reservoir_particles=int(len(tank)), quantum_ml=QT,
        tolerance_ml=0.5, spill_limit=1, refill_mouth=[float(v) for v in mouth],
        frozen_offsets=frozen, mode="constant_speed", speed_m_s=belt.transit_speed,
        measurement="Eight cups, arm stays at the pour mouth, tops up between pours, belt does not stop.",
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
        delta = positions - tank_center
        reservoir = (delta[:, 0] ** 2 + delta[:, 1] ** 2 <= 0.022 ** 2) & (np.abs(delta[:, 2] - 0.5 * tank_height) <= 0.5 * tank_height + SPACING)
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
            vel[index] = 0.0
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
        fluid._rest["particle_q"].assign(initial)
        fluid._kinematic_viscosity = viscosity / 1000.0
        fluid.model.mpm.viscosity.fill_(viscosity)
        fluid.reset()
        latched = latched0.copy()
        pos, _ = pin(latched, ())
        counts = partition(pos, motion.matrix(0.0))
        if counts[:N_CUPS] != [0] * N_CUPS or counts[N_CUPS] != TUBE_N:
            raise ValueError(f"Reset left {counts[:N_CUPS + 1]}")
        ready_q = g.joint_positions(g.PREPARE_END_U).copy()
        q_prev, dq_prev = g.joint_positions(0.0).copy(), np.zeros(7)
        ring = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        inject_local = np.array([[0.004 * np.cos(a), 0.004 * np.sin(a), z]
                                 for z in (0.086, 0.102) for a in ring])
        vmax = amax = 0.0
        peak = early = cross = quiet = 0
        dispatch, held = [], {}
        refilled = 0
        photo = [(0, pos, fluid.state_0.body_q.numpy().copy(), q_prev.copy())] if capture else []
        started = time.perf_counter()
        ident = f"hold_{seed}"
        print(ident, "offsets", [round(float(v), 3) for v in offsets], flush=True)
        with gzip.open(out / f"{ident}.jsonl.gz", "xt", encoding="utf8") as log:
            for frame in range(1, end_frame + 1):
                t_pre = (frame - 1) / 60.0
                block = int((t_pre + 1e-10) / PERIOD)
                local_pre = t_pre - block * PERIOD
                if block < N_CUPS and wet_start - (1.0 / 60.0) <= local_pre < wet_start:
                    motion.pour.assign_cup(block, counts[N_CUPS])
                    refilled = 0
                    print(ident, "tilt", LABELS[block], "tube", round(counts[N_CUPS] * QT, 3),
                          "spill", counts[N_CUPS + 2], flush=True)
                for sub in range(1, 5):
                    q = motion.joints((frame - 1 + sub / 4.0) / 60.0)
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
                phase = motion.clock(t)[1]
                block = int((t + 1e-10) / PERIOD)
                local = t - block * PERIOD
                matrix = motion.matrix(t)
                need = TUBE_HOLD - counts[N_CUPS]
                topping = (phase == "ready" and need > 0 and t > wet_end + 0.15
                           and (local > wet_end + 0.15 or local < wet_start - 0.45))
                slots = []
                if topping:
                    origin, rotation = matrix[:3, 3], matrix[:3, :3]
                    pos_now = fluid.state_0.particle_q.numpy()
                    for local_point in inject_local:
                        if len(slots) >= min(4, need):
                            break
                        slot = origin + rotation @ local_point
                        if np.min(np.linalg.norm(pos_now - slot, axis=1)) >= 0.0022:
                            slots.append(slot)
                pos, placed = pin(latched, slots)
                refilled += placed
                if not np.isfinite(pos).all():
                    raise ValueError("Nonfinite particles")
                counts = partition(pos, matrix)
                peak = max(peak, counts[N_CUPS + 2])
                speed = belt.speed(t)
                if speed <= 0.0 or abs(speed - belt.pitch / PERIOD) > 1e-8:
                    raise ValueError("Conveyor stopped")
                low = glass @ matrix[:3, :3].T + matrix[:3, 3]
                clipped = low[low[:, 2] <= belt.station[2] + g.BEAKER_HEIGHT]
                if float(low[:, 2].min()) <= g.TABLE_TOP_Z or any(
                        len(clipped) and np.min(np.linalg.norm(clipped[:, :2] - center[:2], axis=1))
                        <= g.BEAKER_RADIUS + g.BEAKER_THICKNESS for center in belt.centers(t)):
                    raise ValueError("Tube clearance")
                for cup in range(N_CUPS):
                    if block < cup and counts[cup]:
                        early = max(early, counts[cup])
                for done, amount in held.items():
                    cross = max(cross, abs(counts[done] - amount))
                settled = np.max(np.abs(q - ready_q)) < 1e-6 and counts[N_CUPS + 1] == 0 and phase == "ready"
                quiet = quiet + 1 if settled else 0
                if frame % period_frames == 0 and (frame // period_frames - 1) < N_CUPS:
                    done = frame // period_frames - 1
                    held[done] = counts[done]
                    dispatch.append(dict(label=LABELS[done], dose_ml=counts[done] * QT,
                                         tube_ml=(counts[N_CUPS] - refilled) * QT,
                                         spill=counts[N_CUPS + 2], t_s=t))
                    print(ident, LABELS[done], round(counts[done] * QT, 3), "kept",
                          round((counts[N_CUPS] - refilled) * QT, 3), "tube",
                          round(counts[N_CUPS] * QT, 3), "spill", counts[N_CUPS + 2], flush=True)
                if capture and frame % 6 == 0:
                    photo.append((frame, pos.copy(), fluid.state_0.body_q.numpy().copy(), q.copy()))
                log.write(json.dumps([frame, phase, speed, quiet, counts[N_CUPS], counts[N_CUPS + 2]],
                                     allow_nan=False) + "\n")
        if capture and photo:
            np.savez_compressed(out / "first_test_view.npz",
                                frames=np.array([item[0] for item in photo]),
                                particles=np.stack([item[1] for item in photo]),
                                bodies=np.stack([item[2] for item in photo]),
                                joints=np.stack([item[3] for item in photo]))
        doses = np.array([item["dose_ml"] for item in dispatch])
        good = np.abs(doses - TARGET) <= 0.5
        passed = bool(len(dispatch) == N_CUPS and good.all() and peak <= 1 and early == 0
                      and cross == 0 and quiet >= 12)
        row = dict(id=ident, seed=seed, offsets=list(map(float, offsets)), doses_ml=doses.tolist(),
                   cup_accuracy=good.tolist(), dispatch=dispatch, peak_spill=peak, early_particles=early,
                   after_dispatch_change_particles=cross, final_quiet=quiet, passed=passed,
                   viscosity=viscosity, max_joint_speed_ratio=vmax, max_joint_accel=amax,
                   wall_s=time.perf_counter() - started, events=motion.pour.events)
        with (out / "episodes.jsonl").open("a", encoding="utf8") as journal:
            journal.write(json.dumps(row, allow_nan=False) + "\n")
        print(ident, "pass", passed, "doses", np.round(doses, 3).tolist(), flush=True)
        return row

    offsets = list(frozen)
    history, accepted = [], []
    for seed in SEEDS:
        if len(accepted) == 3:
            break
        row = episode(seed, offsets, capture=(len(accepted) == 0))
        history.append(row)
        if row["passed"]:
            accepted.append(row)
        else:
            accepted.clear()
            offsets = retune(g, offsets, row)
            print("RETUNE", [round(v, 4) for v in offsets], flush=True)
    save(out / "summary.json", dict(complete=len(accepted) == 3, finished=utc(), passed=len(accepted),
                                    offsets=list(map(float, offsets)), episodes=history))
    return accepted, history


def write_report(out, accepted, history):
    lines = ["# 停在工位上连续倒", "",
             "机械臂不再回到远处的原位。倒完后试管回到杯口上方的待倒角度，等待下一只烧杯，并在这段时间里把刚倒出的水补回试管。传送带不停，每一只经过的烧杯都倒。合格区间 9.5–10.5 mL。",
             ""]
    for row in history:
        lines.append(f"## 初态 {row['seed']}  合格 {row['passed']}")
        lines.append("")
        lines.append("|杯|水量 mL|开倒时管内 mL|累计洒出|")
        lines.append("|---|---:|---:|---:|")
        sources = {event["cup"]: event["source_start_ml"] for event in row["events"]}
        for index, item in enumerate(row["dispatch"]):
            lines.append(f"|{item['label']}|{item['dose_ml']:.3f}|{sources.get(index, 0):.3f}|{item['spill']}|")
        lines.append("")
    lines.append(f"连续通过 {len(accepted)} / 3 轮。")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    out = ROOT / "droplet_out/pour_policy_conveyor/hold_001"
    out.mkdir(parents=True, exist_ok=False)
    try:
        from train_target_volume_policy import configure_sdk
        configure_sdk()
        accepted, history = run(out)
        write_report(out, accepted, history)
    except BaseException:
        save(out / "failure.json", dict(error=traceback.format_exc(), utc=utc()))
        raise
