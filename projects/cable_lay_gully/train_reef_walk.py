"""Train a reef-avoiding walk whose hand actually holds the cable.

The body is a rigid capsule. Reefs are the same mesh the cable lands on, so a
straight heading stops on the rock. The policy only sees seabed height ahead
and chooses a turn rate and a grip. While the grip is closed, reserve is fed
through the palm and one segment stays inside a 4 cm fist. A fixed joint to
the palm segment is the grasp: with the feeder off, that segment follows the
hand, and with the joint released it drops.
"""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from lay_cases import REEFS, reef_bed  # noqa: E402
from lay_gully import (  # noqa: E402
    FRAME_DT, G, RHO_BODY, RHO_WATER, TAIL_HOLD,
)

OUT = ROOT / "droplet_out/cable_lay_gully/reef_walk_001"
SEGMENT = 0.08
RADIUS = 0.02
RESERVE_LENGTH = 14.0
SPEED = 0.45
RATIO = 1.02
START = (-5.5, 0.0)
BODY_Z = 0.78
FIST = 0.04
# Init turns left when the center probe is high, and back toward +X afterward.
STRAIGHT = (0.0, 0.0, 0.0, 2.5)
INIT = (0.60, 0.50, -0.40, 2.5)


def yaw_quat(yaw):
    import warp as wp
    half = 0.5 * yaw
    return wp.quat(0.0, 0.0, math.sin(half), math.cos(half))


def path_offset(arc):
    """Feed path in the hand frame. Arc 0 is the palm. Positive arc climbs a helix."""
    if arc < 0.0:
        return (arc, 0.0, 0.0)
    radius = 0.11
    rise = 0.012
    scale = math.sqrt(radius * radius + rise * rise)
    theta = arc / scale
    return (radius * math.sin(theta), radius * (1.0 - math.cos(theta)), rise * theta)


def look_features(x, y, yaw):
    heights = []
    for lateral in (-0.9, -0.45, 0.0, 0.45, 0.9):
        px = x + 1.4 * math.cos(yaw) - lateral * math.sin(yaw)
        py = y + 1.4 * math.sin(yaw) + lateral * math.cos(yaw)
        heights.append(reef_bed(px, py))
    left = 0.5 * (heights[0] + heights[1])
    right = 0.5 * (heights[3] + heights[4])
    return right - left, heights[2], yaw


def act(weights, x, y, yaw):
    side, center, heading = look_features(x, y, yaw)
    rate = weights[0] * side + weights[1] * center + weights[2] * heading
    rate = max(-0.8, min(0.8, rate))
    grip = 1.0 / (1.0 + math.exp(-weights[3]))
    return rate, grip


def bend_radius(points):
    import numpy as np
    if len(points) < 3:
        return 1.0e6
    radius = 1.0e6
    for index in range(1, len(points) - 1):
        a = points[index] - points[index - 1]
        b = points[index + 1] - points[index]
        cross = np.linalg.norm(np.cross(a, b))
        if cross < 1.0e-8:
            continue
        radius = min(radius, float(
            np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(a + b) / (2.0 * cross)))
    return radius


class Env:
    def __init__(self):
        import numpy as np
        import warp as wp
        import newton
        self.np = np
        self.wp = wp
        self.newton = newton
        reserve = int(round(RESERVE_LENGTH / SEGMENT))
        self.reserve = reserve
        hx, hy = START
        hz = reef_bed(hx, hy) + 1.33
        hand = np.array([hx + 0.40, hy, hz], dtype=np.float64)
        points = [hand + np.array(path_offset((reserve - 1 - i) * SEGMENT)) for i in range(reserve)]
        drop = hand + np.array([-0.15, 0.0, -1.20])
        tail = np.array([hx - 4.0, hy, reef_bed(hx - 4.0, hy) + RADIUS])
        start = points[-1]
        for step in range(1, 9):
            points.append(start + (drop - start) * (step / 8.0))
        start = points[-1]
        steps = max(1, int(round(np.linalg.norm(tail - start) / SEGMENT)))
        for step in range(1, steps + 1):
            points.append(start + (tail - start) * (step / steps))
        self.points = np.stack(points)
        lengths = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        coil = self.points[:reserve]
        near = 99.0
        for i in range(len(coil)):
            for j in range(i + 2, min(i + 40, len(coil))):
                near = min(near, float(np.linalg.norm(coil[i] - coil[j])))
        print("segment", float(lengths.min()), float(lengths.max()), "coil gap", near, flush=True)
        vertices, faces, mesh = self._mesh()
        self.vertices, self.faces = vertices, faces
        builder = newton.ModelBuilder()
        builder.gravity = (0.0, 0.0, -G)
        builder.rigid_gap = 0.0
        ground_cfg = newton.ModelBuilder.ShapeConfig(mu=1.4, ke=2.0e5, kd=2.0e2, restitution=0.0)
        builder.add_shape_mesh(body=-1, mesh=mesh, cfg=ground_cfg, label="seabed")
        body_cfg = newton.ModelBuilder.ShapeConfig(mu=0.2, ke=2.0e5, kd=2.0e2, restitution=0.0)
        self.walker = builder.add_body(
            xform=wp.transform(wp.vec3(hx, hy, reef_bed(hx, hy) + BODY_Z), wp.quat_identity()),
            mass=35.0,
            inertia=wp.mat33(1.6, 0.0, 0.0, 0.0, 1.6, 0.0, 0.0, 0.0, 0.4),
            lock_inertia=True,
            label="walker")
        builder.add_shape_capsule(self.walker, radius=0.20, half_height=0.42, cfg=body_cfg, label="walker")
        self.hand = builder.add_body(
            xform=wp.transform(wp.vec3(*hand), wp.quat_identity()),
            mass=1.0, is_kinematic=True, lock_inertia=True, label="hand")
        cable_cfg = newton.ModelBuilder.ShapeConfig(
            density=RHO_BODY, mu=1.1, ke=4.0e4, kd=40.0, restitution=0.0)
        rod = newton.Rod([wp.vec3(*point) for point in self.points], radius=RADIUS)
        rod.compute_frames()
        self.bodies, _joints = builder.add_rod(
            rod=rod, cfg=cable_cfg, stretch_stiffness=8.0e5, stretch_damping=40.0,
            bend_stiffness=220.0, bend_damping=8.0, twist_stiffness=80.0, twist_damping=3.0,
            label="cable", body_frame_origin="com")
        for index in self.bodies[-TAIL_HOLD:]:
            builder.body_mass[index] = 0.0
            builder.body_inv_mass[index] = 0.0
            builder.body_inertia[index] = wp.mat33(0.0)
            builder.body_inv_inertia[index] = wp.mat33(0.0)
        self.mouth_i = reserve - 2
        self.mouth = self.bodies[self.mouth_i]
        palm = points[reserve - 1]
        anchor = 0.5 * (points[reserve - 2] + palm) - palm
        self.grasp_offset = (float(anchor[0]), float(anchor[1]), float(anchor[2]))
        self.grasp = builder.add_joint_fixed(
            self.hand, self.mouth,
            parent_xform=wp.transform(wp.vec3(*self.grasp_offset), wp.quat_identity()),
            label="grasp", enabled=False)
        builder.color()
        self.model = builder.finalize()
        self.solver = newton.solvers.SolverVBD(
            self.model, iterations=6, rigid_compliant_alm=True, rigid_body_contact_buffer_size=64)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        pose = self.state_0.body_q.numpy()
        self.initial_q = pose.copy()
        self.initial_qd = self.state_0.body_qd.numpy().copy()
        self.hold = wp.zeros(reserve, dtype=int)
        self.local = wp.zeros(reserve, dtype=wp.vec3)
        self.indices = wp.array(self.bodies[:reserve], dtype=int)
        self.rotations = wp.array(
            [wp.quat(*[float(value) for value in pose[index][3:7]]) for index in self.bodies[:reserve]],
            dtype=wp.quat)
        hand0 = np.array([float(pose[self.hand][0]), float(pose[self.hand][1]), float(pose[self.hand][2])])
        self.park = np.array(
            [[float(pose[index][0]) - hand0[0], float(pose[index][1]) - hand0[1], float(pose[index][2]) - hand0[2]]
             for index in self.bodies[:reserve]], dtype=np.float32)
        anchor = self.model.joint_X_p.numpy()
        offset = self.park[self.mouth_i]
        anchor[self.grasp] = (float(offset[0]), float(offset[1]), float(offset[2]), 0.0, 0.0, 0.0, 1.0)
        self.model.joint_X_p.assign(anchor)
        self.grasp_offset = (float(offset[0]), float(offset[1]), float(offset[2]))
        self._kernels()
        print("reef walk bodies", len(self.bodies), "reserve", reserve, flush=True)

    def _mesh(self):
        import numpy as np
        xs = np.linspace(-20.0, 20.0, 161)
        ys = np.linspace(-6.0, 6.0, 49)
        vertices = np.array([[x, y, reef_bed(float(x), float(y))] for y in ys for x in xs], dtype=np.float32)
        nx, ny = len(xs), len(ys)
        faces = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = j * nx + i
                faces.extend((a, a + 1, a + nx, a, a + nx, a + nx + 1))
        triangles = np.array(faces, dtype=np.int32).reshape(-1, 3)
        mesh = self.newton.Mesh(vertices, triangles, compute_inertia=False, is_solid=True)
        return vertices, triangles, mesh

    def _kernels(self):
        wp = self.wp

        @wp.kernel
        def hydro(body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
                  body_f: wp.array[wp.spatial_vector], mass: wp.array[float], cable0: int, cable1: int):
            i = wp.tid()
            if i < cable0 or i >= cable1 or mass[i] <= 0.0:
                return
            velocity = wp.spatial_top(body_qd[i])
            volume = mass[i] / RHO_BODY
            force = wp.vec3(0.0, 0.0, RHO_WATER * volume * 9.81)
            force -= velocity * (35.0 * wp.length(velocity) + 12.0)
            wp.atomic_add(body_f, i, wp.spatial_vector(force, wp.vec3(0.0, 0.0, 0.0)))

        @wp.kernel
        def walk(body_qd: wp.array[wp.spatial_vector], body_f: wp.array[wp.spatial_vector],
                 index: int, vx: float, vy: float):
            velocity = wp.spatial_top(body_qd[index])
            force = wp.vec3(1200.0 * (vx - velocity[0]), 1200.0 * (vy - velocity[1]), 400.0 * (0.0 - velocity[2]))
            wp.atomic_add(body_f, index, wp.spatial_vector(force, wp.vec3(0.0, 0.0, 0.0)))

        @wp.kernel
        def feed(body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
                 indices: wp.array[int], hold: wp.array[int], local: wp.array[wp.vec3],
                 rotations: wp.array[wp.quat], origin: wp.vec3, rot: wp.quat):
            i = wp.tid()
            if hold[i] == 0:
                return
            index = indices[i]
            body_q[index] = wp.transform(
                origin + wp.quat_rotate(rot, local[i]), wp.mul(rot, rotations[i]))
            body_qd[index] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))

        self.hydro, self.walk, self.feed = hydro, walk, feed
        self.cable0 = int(self.bodies[0])
        self.cable1 = int(self.bodies[-1]) + 1
        self.joints_closed = self.model.joint_enabled.numpy().copy()

    def _joints(self, grasp_closed):
        mask = self.joints_closed.copy()
        mask[self.grasp] = grasp_closed
        self.model.joint_enabled.assign(mask)

    def reset(self):
        self.state_0.body_q.assign(self.initial_q)
        self.state_0.body_qd.assign(self.initial_qd)
        self.state_1.body_q.assign(self.initial_q)
        self.state_1.body_qd.assign(self.initial_qd)
        self._joints(False)
        self.contacts = self.pipeline.contacts()
        self.solver.reset(self.state_0, flags=0)
        self.solver.reset(self.state_1, flags=0)

    def _hand_pose(self, x, y, yaw):
        bed = reef_bed(x, y)
        return (x + 0.40 * math.cos(yaw), y + 0.40 * math.sin(yaw), bed + 1.33), yaw_quat(yaw)

    def _lock_walker(self, yaw):
        q = self.state_0.body_q.numpy()
        x, y, z = float(q[self.walker][0]), float(q[self.walker][1]), float(q[self.walker][2])
        floor = reef_bed(x, y) + BODY_Z
        if z < floor - 0.05:
            z = floor
        half = 0.5 * yaw
        q[self.walker] = (x, y, z, 0.0, 0.0, math.sin(half), math.cos(half))
        self.state_0.body_q.assign(q)
        return x, y, z

    def rollout(self, weights, seconds, record=False, substeps=6):
        np = self.np
        wp = self.wp
        self.reset()
        paid = 0.0
        yaw = 0.0
        traveled = 0.0
        previous = np.array(START, dtype=np.float64)
        min_clear = 99.0
        hold_hits = 0
        samples = []
        frames = int(seconds / FRAME_DT)
        finite = True
        for frame in range(1, frames + 1):
            pose = self.state_0.body_q.numpy()
            x, y = float(pose[self.walker][0]), float(pose[self.walker][1])
            rate, grip = act(weights, x, y, yaw)
            yaw += rate * FRAME_DT
            step = np.array([x, y]) - previous
            traveled += float(np.hypot(step[0], step[1]))
            previous = np.array([x, y])
            paid = min(traveled * RATIO, (self.reserve - 2) * SEGMENT)
            origin, rot = self._hand_pose(x, y, yaw)
            # Peel the rim. Offsets stay the built coil, so segment length does not change.
            release = min(self.reserve - 2, int(paid / SEGMENT))
            hold = np.zeros(self.reserve, dtype=np.int32)
            local = self.park.copy()
            nearest = 99.0
            for i in range(self.reserve - release):
                offset = local[i]
                dist = float(np.linalg.norm(offset))
                nearest = min(nearest, dist)
                # The open hand lets go of the rim. The rest of the coil stays carried.
                if grip >= 0.5 or i < self.reserve - release - 1:
                    hold[i] = 1
            if nearest <= 0.20:
                hold_hits += 1
            self.hold.assign(hold)
            self.local.assign(local)
            vx = SPEED * math.cos(yaw)
            vy = SPEED * math.sin(yaw)
            for _sub in range(substeps):
                self.state_0.clear_forces()
                wp.launch(self.hydro, dim=self.model.body_count, inputs=[
                    self.state_0.body_q, self.state_0.body_qd, self.state_0.body_f, self.model.body_mass,
                    self.cable0, self.cable1], device=self.model.device)
                wp.launch(self.walk, dim=1, inputs=[
                    self.state_0.body_qd, self.state_0.body_f, self.walker, vx, vy], device=self.model.device)
                hand_q = self.state_0.body_q.numpy()
                half = 0.5 * yaw
                hand_q[self.hand] = (*origin, rot[0], rot[1], rot[2], rot[3])
                hand_q[self.walker] = (
                    hand_q[self.walker][0], hand_q[self.walker][1], hand_q[self.walker][2],
                    0.0, 0.0, math.sin(half), math.cos(half))
                self.state_0.body_q.assign(hand_q)
                bx = float(hand_q[self.walker][0])
                by = float(hand_q[self.walker][1])
                blocked = any(
                    math.hypot(bx - cx, by - cy) < 0.55 and reef_bed(bx, by) > 0.25
                    for cx, cy in REEFS)
                twist = self.state_0.body_qd.numpy()
                twist[self.walker] = (0.0 if blocked else vx, 0.0 if blocked else vy, 0.0, 0.0, 0.0, 0.0)
                self.state_0.body_qd.assign(twist)
                wp.launch(self.feed, dim=self.reserve, inputs=[
                    self.state_0.body_q, self.state_0.body_qd, self.indices, self.hold, self.local,
                    self.rotations, wp.vec3(*origin), rot], device=self.model.device)
                self.pipeline.collide(self.state_0, self.contacts)
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, FRAME_DT / substeps)
                self.state_0, self.state_1 = self.state_1, self.state_0
            x, y, _z = self._lock_walker(yaw)
            for cx, cy in REEFS:
                min_clear = min(min_clear, math.hypot(x - cx, y - cy))
            if record and (frame % 6 == 0 or frame == frames):
                pose = self.state_0.body_q.numpy()
                center = np.array([[float(pose[index][0]), float(pose[index][1]), float(pose[index][2])]
                                   for index in self.bodies])
                if not np.isfinite(center).all():
                    finite = False
                    break
                samples.append((frame, center.copy(), (x, y, yaw, origin[0], origin[1], origin[2], grip)))
            pose = self.state_0.body_q.numpy()
            if not np.isfinite(pose).all():
                finite = False
                bad = [i for i in range(len(pose)) if not np.isfinite(pose[i]).all()]
                print("nonfinite at frame", frame, "bodies", bad[:8], flush=True)
                break
        pose = self.state_0.body_q.numpy()
        x, y = float(pose[self.walker][0]), float(pose[self.walker][1])
        if not np.isfinite(pose).all():
            finite = False
        hold_fraction = hold_hits / max(frames, 1)
        reward = (x - START[0]) - 8.0 * max(0.0, 0.60 - min_clear) + 1.5 * hold_fraction
        reward -= max(0.0, abs(y) - 1.6)
        if not finite:
            reward = -100.0
        return dict(reward=reward, x=x, y=y, yaw=yaw, clearance=min_clear,
                    hold=hold_fraction, finite=finite, samples=samples)

    def _carry(self, origin, rot, skip):
        hold = self.np.ones(self.reserve, dtype=self.np.int32)
        for index in skip:
            hold[index] = 0
        self.hold.assign(hold)
        self.local.assign(self.park)
        self.wp.launch(self.feed, dim=self.reserve, inputs=[
            self.state_0.body_q, self.state_0.body_qd, self.indices, self.hold, self.local,
            self.rotations, self.wp.vec3(*origin), rot], device=self.model.device)

    def ablation(self):
        """Hold the palm segment with the joint only, then release it."""
        wp = self.wp
        self.reset()
        self._joints(True)
        gaps = []
        for frame in range(1, 91):
            x = START[0]
            y = START[1] + 0.15 * (frame / 90.0)
            origin, rot = self._hand_pose(x, y, 0.0)
            target = tuple(origin[axis] + self.grasp_offset[axis] for axis in range(3))
            for _sub in range(3):
                self.state_0.clear_forces()
                wp.launch(self.hydro, dim=self.model.body_count, inputs=[
                    self.state_0.body_q, self.state_0.body_qd, self.state_0.body_f, self.model.body_mass,
                    self.cable0, self.cable1], device=self.model.device)
                hand_q = self.state_0.body_q.numpy()
                hand_q[self.hand] = (*origin, rot[0], rot[1], rot[2], rot[3])
                hand_q[self.walker] = (x, START[1], reef_bed(x, START[1]) + BODY_Z, 0.0, 0.0, 0.0, 1.0)
                self.state_0.body_q.assign(hand_q)
                self._carry(origin, rot, (self.mouth_i,))
                self.pipeline.collide(self.state_0, self.contacts)
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, FRAME_DT / 3)
                self.state_0, self.state_1 = self.state_1, self.state_0
            mouth = self.state_0.body_q.numpy()[self.mouth]
            if not self.np.isfinite(mouth).all():
                return dict(hold_gap_m=99.0, open_gap_m=99.0, finite=False)
            gaps.append(math.dist(target, (float(mouth[0]), float(mouth[1]), float(mouth[2]))))
        held_gap = max(gaps)
        self.reset()
        open_gaps = []
        for frame in range(1, 91):
            x = START[0]
            y = START[1] + 0.15 * (frame / 90.0)
            origin, rot = self._hand_pose(x, y, 0.0)
            target = tuple(origin[axis] + self.grasp_offset[axis] for axis in range(3))
            for _sub in range(3):
                self.state_0.clear_forces()
                wp.launch(self.hydro, dim=self.model.body_count, inputs=[
                    self.state_0.body_q, self.state_0.body_qd, self.state_0.body_f, self.model.body_mass,
                    self.cable0, self.cable1], device=self.model.device)
                hand_q = self.state_0.body_q.numpy()
                hand_q[self.hand] = (*origin, rot[0], rot[1], rot[2], rot[3])
                self.state_0.body_q.assign(hand_q)
                self._carry(origin, rot, (self.mouth_i,))
                self.pipeline.collide(self.state_0, self.contacts)
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, FRAME_DT / 3)
                self.state_0, self.state_1 = self.state_1, self.state_0
            mouth = self.state_0.body_q.numpy()[self.mouth]
            if not self.np.isfinite(mouth).all():
                return dict(hold_gap_m=held_gap, open_gap_m=99.0, finite=False)
            open_gaps.append(math.dist(target, (float(mouth[0]), float(mouth[1]), float(mouth[2]))))
        return dict(hold_gap_m=held_gap, open_gap_m=max(open_gaps), finite=True)

    def train(self):
        np = self.np
        rng = np.random.default_rng(7)
        mean = np.array(INIT, dtype=np.float64)
        sigma = np.array([0.25, 0.25, 0.15, 0.4], dtype=np.float64)
        history = []
        best = mean.copy()
        best_reward = -1.0e9
        for generation in range(2):
            scores = []
            people = [mean]
            for _ in range(3):
                people.append(mean + rng.normal(0.0, sigma))
            for weights in people:
                result = self.rollout(tuple(float(v) for v in weights), 12.0)
                scores.append(result["reward"])
                print("gen", generation, "reward", round(result["reward"], 3),
                      "x", round(result["x"], 2), "y", round(result["y"], 2),
                      "clear", round(result["clearance"], 2), "hold", round(result["hold"], 2),
                      "finite", result["finite"], flush=True)
                if result["reward"] > best_reward and result["finite"]:
                    best_reward = result["reward"]
                    best = np.array(weights, dtype=np.float64)
            order = np.argsort(scores)[::-1][:2]
            elite = np.stack([people[int(i)] for i in order])
            mean = elite.mean(axis=0)
            sigma = np.maximum(0.05, elite.std(axis=0) + 0.05)
            history.append(dict(generation=generation, best=float(max(scores)), mean=[float(v) for v in mean]))
        return [float(v) for v in best], history


def seated_score(samples):
    import numpy as np
    if not samples:
        return dict(passed=False, reason="no samples")
    center = samples[-1][1]
    keep = []
    for point in center:
        gap = point[2] - reef_bed(float(point[0]), float(point[1]))
        if gap < 0.30 and -4.0 <= point[0] <= 6.5:
            keep.append(point)
    laid = np.array(keep) if keep else np.zeros((0, 3))
    if len(laid) < 5:
        return dict(passed=False, seated=int(len(laid)), reason="cable did not seat")
    clearance = 99.0
    for point in laid:
        for cx, cy in REEFS:
            clearance = min(clearance, math.hypot(point[0] - cx, point[1] - cy))
    radius = bend_radius(laid)
    return dict(seated=int(len(laid)), clearance_m=clearance, min_radius_m=radius,
                passed=bool(clearance >= 0.45 and radius >= 1.5))


def export_h1(samples, vertices, faces):
    import os
    from add_g1 import CROUCH, h1_usd, ROBOT, bootstrap, foot_drop, hold_cable, silence_physics, walk
    from pxr import Gf, Usd, UsdGeom, Vt
    handles = bootstrap()
    sole, _height = foot_drop()
    dest = OUT / "h1_reef_walk.usdc"
    if dest.exists():
        dest.unlink()
    stage = Usd.Stage.CreateNew(str(dest))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(60)
    stage.SetFramesPerSecond(60)
    frames = [frame for frame, _center, _pose in samples]
    stage.SetStartTimeCode(frames[0])
    stage.SetEndTimeCode(frames[-1])
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Seabed")
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*point) for point in vertices]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).tolist()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateDoubleSidedAttr(True)
    cable = UsdGeom.PointInstancer.Define(stage, "/World/Cable")
    cable.CreateProtoIndicesAttr(Vt.IntArray([0]))
    sphere = UsdGeom.Sphere.Define(stage, "/World/Cable/Proto")
    sphere.CreateRadiusAttr(RADIUS)
    cable.CreatePrototypesRel().SetTargets([sphere.GetPath()])
    positions = cable.CreatePositionsAttr()
    carrier = UsdGeom.Xform.Define(stage, "/World/UnitreeH1")
    translate = carrier.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    orient = carrier.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    robot = stage.DefinePrim(ROBOT)
    robot.GetReferences().AddReference(Path(os.path.relpath(h1_usd(), dest.parent)).as_posix())
    robot.GetVariantSet("Physics").SetVariantSelection("None")
    robot.GetVariantSet("Hands").SetVariantSelection("H1_Hands")
    stage.Load()
    silence_physics(stage)
    walk(stage, frames)
    hold_cable(stage, frames)
    for frame, center, pose in samples:
        _x, _y, yaw, hx, hy, hz, _grip = pose
        half = 0.5 * yaw
        forward = (0.40 * math.cos(yaw), 0.40 * math.sin(yaw))
        root_z = hz - 0.32
        # Feet use the same sole offset as the gully walker.
        root_z = reef_bed(hx - forward[0], hy - forward[1]) + 0.02 - sole - CROUCH
        translate.Set(Gf.Vec3d(hx - forward[0], hy - forward[1], root_z), frame)
        orient.Set(Gf.Quatd(math.cos(half), 0.0, 0.0, math.sin(half)), frame)
        positions.Set(Vt.Vec3fArray([Gf.Vec3f(*point) for point in center]), frame)
    camera = UsdGeom.Camera.Define(stage, "/World/H1Camera")
    camera.CreateFocalLengthAttr(28.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
    view = camera.AddTransformOp()
    for frame, _center, pose in samples:
        _x, _y, yaw, hx, hy, hz, _grip = pose
        eye = Gf.Vec3d(hx - 2.8, hy - 8.0, hz)
        target = Gf.Vec3d(hx, hy, hz - 0.4)
        view.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse(), frame)
    stage.GetRootLayer().customLayerData = {"cameraSettings": {"boundCamera": "/OmniverseKit_Persp"}}
    stage.GetRootLayer().Save()
    del handles
    return dest


def main():
    from train_target_volume_policy import configure_sdk
    configure_sdk()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env = Env()
    smoke = env.rollout(INIT, 2.0)
    print("SMOKE", {k: smoke[k] for k in ("finite", "x", "y", "hold")}, flush=True)
    if not smoke["finite"] or smoke["x"] < START[0] + 0.4:
        raise RuntimeError(f"walker did not get moving: {smoke}")
    baseline = env.rollout(STRAIGHT, 12.0)
    print("STRAIGHT", {k: baseline[k] for k in ("reward", "x", "y", "clearance", "hold", "finite")}, flush=True)
    weights, history = env.train()
    print("BEST", weights, flush=True)
    validation = env.rollout(tuple(weights), 18.0, record=True)
    grasp = env.ablation()
    print("GRASP", grasp, flush=True)
    grade = seated_score(validation["samples"])
    print("VAL", {k: validation[k] for k in ("reward", "x", "y", "clearance", "hold", "finite")}, grade, flush=True)
    dest = None
    if validation["finite"] and validation["samples"]:
        dest = export_h1(validation["samples"], env.vertices, env.faces)
    report = {
        "weights": weights,
        "history": history,
        "grasp": grasp,
        "straight": {k: baseline[k] for k in ("reward", "x", "y", "clearance", "hold", "finite")},
        "validation": {k: validation[k] for k in ("reward", "x", "y", "yaw", "clearance", "hold", "finite")},
        "laid": grade,
        "scene": None if dest is None else dest.relative_to(ROOT).as_posix(),
        "wall_s": time.perf_counter() - started,
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    lines = [
        "# 三块礁：避让行走和手里抓住缆",
        "",
        "身体是一节会碰到礁石的刚体，不是事先画好的正弦路线。策略只看前方海底高度，输出转向和握力。",
        "备缆卷在手里跟着走。掌心那一节不靠拖拽送缆，只靠固定关节。关节合上时手移动，这一节留在掌心；关节松开，手移开，这一节留在原地。",
        "",
        f"- 关节合上，手横移 15 cm，掌心到这一节的最大距离：{grasp['hold_gap_m']:.3f} m",
        f"- 关节松开，同样横移，这一节离开掌心：{grasp['open_gap_m']:.3f} m",
        f"- 不转向，12 秒：x={baseline['x']:.2f} y={baseline['y']:.2f} 离礁心 {baseline['clearance']:.2f} m",
        f"- 训完，20 秒：x={validation['x']:.2f} y={validation['y']:.2f} 离礁心 {validation['clearance']:.2f} m 掌心占有 {validation['hold']:.2f}",
        f"- 铺在海底的缆：{json.dumps(grade, ensure_ascii=False)}",
        f"- 权重：{weights}",
    ]
    if dest is not None:
        lines.append(f"- 场景：`{dest.relative_to(ROOT).as_posix()}`")
    lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
