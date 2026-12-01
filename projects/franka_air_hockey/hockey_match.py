"""Physics and presentation for a two-sided, keyboard-playable Franka rink."""
import math
import os
from pathlib import Path

import numpy as np
import omni.usd
import omni.physics.tensors as tensors
from isaacsim.core.api import World
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom as G, UsdLux, UsdPhysics as P, UsdShade

from panda_ik import ik, joint_names, qhome, vel

DT = 1 / 240
TOOL = .155
HEIGHT = .112
KEYBOARD_ACCEL_M_S2 = 13.0
KEYBOARD_BRAKE_M_S2 = 26.0
PLAYER_HOME = (.800, 0.)
PUCK_HOME = (.721, 0., .1062)
ROBOT_PUCK_HOME = (.450, 0., PUCK_HOME[2])
ROBOT_HOME_X = .387
GOAL_HALF_WIDTH = .105
END_LINES = (.218, .862)
# Puck-center limits. The side rails extend to 0.236 m, their tops to 0.140 m.
OUTER_RAIL_Y = .236
FLYOUT_Z = .160
PLAYER_MIN = np.array([.579, -.181])
PLAYER_MAX = np.array([.802, .181])


def position(x, y, z):
    return np.array([[x, y, z, 0., 0., 0., 1.]], dtype=np.float32)


def make_rink(s):
    surface = UsdShade.Material.Define(s, "/World/Looks/Slide")
    physics = P.MaterialAPI.Apply(surface.GetPrim())
    physics.CreateStaticFrictionAttr(.009)
    physics.CreateDynamicFrictionAttr(.006)
    physics.CreateRestitutionAttr(.60)

    def paint(name, rgb):
        mat = UsdShade.Material.Define(s, "/World/Looks/" + name)
        shader = UsdShade.Shader.Define(s, mat.GetPath().AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.42)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    table = paint("Ice", (.12, .38, .44))
    rail = paint("Rail", (.12, .16, .20))
    line = paint("Markings", (.82, .92, .90))
    orange = paint("Player", (.94, .26, .045))
    blue = paint("Franka", (.07, .24, .85))
    yellow = paint("Puck", (1., .78, .075))

    def finish(shape, mat, collides):
        p = shape.GetPrim()
        binding = UsdShade.MaterialBindingAPI.Apply(p)
        binding.Bind(mat)
        if collides:
            P.CollisionAPI.Apply(p)
            cfg = PhysxSchema.PhysxCollisionAPI.Apply(p)
            cfg.CreateContactOffsetAttr(.0007)
            cfg.CreateRestOffsetAttr(0.)
            binding.Bind(surface, materialPurpose="physics")
        return p

    def box(name, center, size, mat, collides=True):
        shape = G.Cube.Define(s, "/World/Rink/" + name)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        return finish(shape, mat, collides)

    def cylinder(path, center, radius, h, mat, collides=True):
        shape = G.Cylinder.Define(s, path)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(h)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        return finish(shape, mat, collides)

    relative_asset = Path("assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda")
    robot_asset = Path(os.environ.get("HOCKEY_FRANKA_USD", Path(__file__).resolve().parents[2] / relative_asset))
    if not robot_asset.is_file() and "HOCKEY_FRANKA_USD" not in os.environ:
        robot_asset = Path(os.environ["ISAAC_PATH"]) / relative_asset
    if not robot_asset.is_file():
        raise FileNotFoundError(robot_asset)
    robot = G.Xform.Define(s, "/World/Franka").GetPrim()
    robot.GetReferences().AddReference(robot_asset.as_posix())
    parts = {p.GetName(): p for p in Usd.PrimRange(robot) if p.GetName().startswith("panda_")}
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(P.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
    base = parts["panda_link0"]
    art = PhysxSchema.PhysxArticulationAPI.Apply(base)
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(32)
    art.CreateSolverVelocityIterationCountAttr(8)
    for i, name in enumerate(joint_names):
        angular = i < 7
        drive = P.DriveAPI.Apply(parts[name], "angular" if angular else "linear")
        conv = 180 / math.pi if angular else 1.
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr((2200 if i < 4 else 900) / conv if angular else 1300.)
        drive.CreateDampingAttr((100 if i < 4 else 35) / conv if angular else 18.)
        drive.CreateMaxForceAttr((87, 87, 87, 87, 12, 12, 12, 40, 40)[i])
    hand = parts["panda_hand"].GetPath()
    cylinder(hand.AppendChild("Mallet"), (0, 0, TOOL), .033, .018, blue)
    cylinder(hand.AppendChild("Handle"), (0, 0, .111), .010, .074, blue, False)
    box("Deck", (.54, 0, .080), (.76, .46, .040), table)
    box("Center", (.55, 0, .10012), (.002, .44, .0001), line, False)
    for label, x, color in (("Far", .221, blue), ("Near", .859, orange)):
        box(label + "GoalLine", (x, 0, .10012), (.003, 2 * GOAL_HALF_WIDTH, .0001), color, False)
        seg = .229 - GOAL_HALF_WIDTH
        for suffix, sign in (("L", -1), ("R", 1)):
            box(label + suffix, (x, sign * (GOAL_HALF_WIDTH + seg / 2), .120), (.012, seg, .040), rail)
    for name, y in (("LeftWall", -.23), ("RightWall", .23)):
        box(name, (.54, y, .120), (.65, .012, .040), rail)
    paddle_size = (.033, .018)
    player = cylinder("/World/Player", (*PLAYER_HOME, HEIGHT), *paddle_size, orange)
    P.RigidBodyAPI.Apply(player).CreateKinematicEnabledAttr(True)
    # Tensor kinematic targets move the PhysX collider without writing its USD
    # transform back to the renderer. Draw the paddle from the measured pose.
    G.Imageable(player).MakeInvisible()
    cylinder("/World/PlayerDisplay", (*PLAYER_HOME, HEIGHT), *paddle_size, orange, False)
    cylinder("/World/PlayerDisplay/Grip", (0, 0, .020), .014, .025, orange, False)
    disk = cylinder("/World/Puck", PUCK_HOME, .022, .012, yellow)
    P.RigidBodyAPI.Apply(disk)
    P.MassAPI.Apply(disk).CreateMassAttr(.022)
    PhysxSchema.PhysxRigidBodyAPI.Apply(disk).CreateSleepThresholdAttr(0.)
    PhysxSchema.PhysxContactReportAPI.Apply(disk).CreateThresholdAttr(0.)
    camera = G.Camera.Define(s, "/World/PlayerCamera")
    camera.CreateFocalLengthAttr(23.)
    camera.CreateClippingRangeAttr((.01, 25.))
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(1.26, 0, 1.22), Gf.Vec3d(.55, 0, .12), Gf.Vec3d(0, 0, 1)).GetInverse())
    UsdLux.DomeLight.Define(s, "/World/Studio").CreateIntensityAttr(720.)
    sun = UsdLux.DistantLight.Define(s, "/World/Key")
    sun.CreateIntensityAttr(1450.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-25, 24, -12))
    return str(base.GetPath()), str(hand)


class Match:
    stroke_seconds = .29
    keyboard_sensitivity = None  # Scripted training opponents use the original paddle response.
    def __init__(self):
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60, backend="numpy", device="cpu")
        stage = omni.usd.get_context().get_stage()
        self.base, self.hand = make_rink(stage)
        self.player_display = stage.GetPrimAtPath("/World/PlayerDisplay").GetAttribute("xformOp:translate")
        self.displayed_xyz = None
        self.bind_physics()

    def bind_physics(self):
        self.world.reset()
        self.sim = tensors.create_simulation_view("numpy", backend="physx", stage_id=omni.usd.get_context().get_stage_id())
        self.sim.set_subspace_roots("/")
        self.arm = self.sim.create_articulation_view(self.base)
        self.player = self.sim.create_rigid_body_view("/World/Player")
        self.puck = self.sim.create_rigid_body_view("/World/Puck")
        self.contacts = self.sim.create_rigid_contact_view("/World/Puck", ["/World/Player", self.hand])
        assert self.arm.count == self.player.count == self.puck.count == self.contacts.sensor_count == 1
        assert self.contacts.filter_count == 2
        self.index = np.array([0], np.uint32)
        self.order = [list(self.arm.shared_metatype.dof_names).index(n) for n in joint_names]
        self.home_q = qhome.copy()
        for _ in range(15):
            self.home_q = ik(self.home_q, np.array([ROBOT_HOME_X, 0., HEIGHT]), 0., TOOL)
        self.home_q[7:] = .012
        self.targets = self.arm.get_dof_positions().copy()
        self.ticks = 0
        self.restart()

    def ready(self):
        self.phase = "ready"
        self.dead_reason = None
        self.player_xy = np.array(PLAYER_HOME)
        self.player_velocity = np.zeros(2)
        self.aim = 0.
        self.swing_elapsed = None
        self.previous_xy = None
        self.quiet_steps = 0
        self.round_steps = 0
        self.hit_counts = [0, 0]
        self.last_contact = [False, False]
        self.robot_contact_force_n = 0.
        self.q = self.home_q.copy()
        self.targets[0, self.order] = self.q
        self.arm.set_dof_positions(self.targets, self.index)
        self.arm.set_dof_velocities(np.zeros_like(self.targets), self.index)
        self.arm.set_dof_position_targets(self.targets, self.index)
        player_pose = position(*PLAYER_HOME, HEIGHT)
        self.player.set_transforms(player_pose, self.index)
        self.player.set_kinematic_targets(player_pose, self.index)
        self._sync_player_display()
        serve_spot = ROBOT_PUCK_HOME if self.next_server == "Franka" else PUCK_HOME
        self.puck.set_transforms(position(*serve_spot), self.index)
        self.puck.set_velocities(np.zeros((1, 6), np.float32), self.index)

    def _sync_player_display(self):
        xyz = tuple(float(v) for v in self.player.get_transforms()[0, :3])
        if xyz != self.displayed_xyz:
            self.player_display.Set(Gf.Vec3d(*xyz))
            self.displayed_xyz = xyz

    def restart(self):
        self.scores = [0, 0]
        self.server = self.next_server = None
        self.notice = "Opening serve: Enter for you, F for Franka."
        self.ready()

    def serve(self):
        if self.phase in ("ready", "goal", "dead"):
            self._start_point(self.next_server or "player")

    def robot_serve(self, y=0.):
        if self.phase in ("ready", "goal", "dead") and self.next_server != "player":
            self._start_point("Franka", y)

    def _start_point(self, server, y=0.):
        self.next_server = server
        self.ready()
        self.server = server
        if server == "Franka" and y:
            self.puck.set_transforms(position(ROBOT_PUCK_HOME[0], float(y), ROBOT_PUCK_HOME[2]), self.index)
        self.phase = "live"
        self.notice = ("Franka serves. Defend with the orange paddle." if server == "Franka"
                       else "Your serve. Strike the yellow puck.")

    def pause(self):
        if self.phase == "live":
            self.phase = "paused"
        elif self.phase == "paused":
            self.phase = "live"

    def faceoff(self):
        self.ready()
        side = {"Franka": "Franka to serve", "player": "Your serve", None: "Opening serve"}[self.next_server]
        self.notice = f"Face-off. {side}. Press Enter to start."

    def _dead_ball(self, reason):
        self.phase = "dead"
        self.dead_reason = reason
        self.notice = reason + "."

    def _robot_observation(self):
        return self.puck.get_transforms()[0]

    def _robot(self, disk):
        if self.previous_xy is not None and self.swing_elapsed is None:
            v = (disk[:2] - self.previous_xy) * 60.
            if v[0] < -.026:
                eta = (.451 - disk[0]) / v[0]
                # Fold the projected track across the two side walls.
                limit = .202
                free_y = disk[1] + max(eta, 0.) * v[1]
                bounce_y = limit - abs((free_y + limit) % (4*limit) - 2*limit)
                self.aim = float(np.clip(bounce_y, -.176, .176))
                if -.10 < eta <= .15:
                    self.swing_elapsed = 0.
            elif disk[0] < .49 and abs(v[0]) < .075:
                self.aim = float(np.clip(disk[1], -.176, .176))
                self.swing_elapsed = 0.
        self.previous_xy = disk[:2].copy()
        self._move_robot()

    def _move_robot(self):
        offset = 0.
        if self.swing_elapsed is not None:
            t = self.swing_elapsed
            forward_s = self.stroke_seconds
            fraction = min(t / forward_s, 1.) if t <= forward_s else max(0., 1.-(t-forward_s)/.24)
            offset = .107 * fraction**2 * (3.-2.*fraction)
            self.swing_elapsed = None if t >= forward_s + .24 else t + 1/60
        self._drive_robot(ROBOT_HOME_X + offset, self.aim)

    def _drive_robot(self, x, y):
        ref = ik(self.q, np.array([x, y, HEIGHT]), 0., TOOL)
        self.q += np.clip(ref-self.q, -vel*4*DT*.8, vel*4*DT*.8)
        self.q[7:] = .012
        self.targets[0, self.order] = self.q
        self.arm.set_dof_position_targets(self.targets, self.index)

    def step(self, forward=0, side=0):
        if self.phase != "live":
            return
        axis = np.array([-forward, side], dtype=float)
        axis /= max(1., np.linalg.norm(axis))
        desired = .52 * axis
        max_delta = 3.5 * DT
        if self.keyboard_sensitivity is not None:
            # Release or reverse one axis without braking the other axis.
            opposed = self.player_velocity * desired < 0.
            braking = opposed | (desired == 0.)
            max_delta = np.where(braking, KEYBOARD_BRAKE_M_S2, KEYBOARD_ACCEL_M_S2) * self.keyboard_sensitivity * DT
            desired = np.where(opposed, 0., desired)
        self.player_velocity += np.clip(desired - self.player_velocity, -max_delta, max_delta)
        target_xy = self.player_xy + self.player_velocity * DT
        self.player_xy = np.clip(target_xy, PLAYER_MIN, PLAYER_MAX)
        if self.keyboard_sensitivity is not None:
            # A held key at a rail must not build up velocity into the rail.
            at_limit = ((self.player_xy <= PLAYER_MIN) & (self.player_velocity < 0.)) | (
                (self.player_xy >= PLAYER_MAX) & (self.player_velocity > 0.))
            self.player_velocity[at_limit] = 0.
        self.player.set_kinematic_targets(position(*self.player_xy, HEIGHT), self.index)
        if self.round_steps % 4 == 0:
            self._robot(self._robot_observation())
        previous_puck_xyz = self.puck.get_transforms()[0, :3].copy()
        self.world.step(render=False)
        self._sync_player_display()
        self.round_steps += 1
        self.ticks += 1
        disk = self.puck.get_transforms()[0]
        speed = self.puck.get_velocities()[0, :3]
        if not np.isfinite(disk).all() or not np.isfinite(speed).all():
            self._dead_ball("Invalid puck state")
            return
        force = self.contacts.get_normal_contact_force_matrix(DT).reshape(2,3)
        self.robot_contact_force_n = float(np.linalg.norm(force[1]))
        touch = np.linalg.norm(force, axis=1) > .01
        for i in range(2):
            if touch[i] and not self.last_contact[i]:
                self.hit_counts[i] += 1
        self.last_contact = touch.tolist()
        # Judge the crossing itself, so a disk behind or above a goal can't score by falling.
        x, y, z = disk[:3]
        if x < END_LINES[0] or x > END_LINES[1]:
            scorer = 0 if x < END_LINES[0] else 1
            if END_LINES[0] <= previous_puck_xyz[0] <= END_LINES[1]:
                fraction = (END_LINES[scorer] - previous_puck_xyz[0]) / (x - previous_puck_xyz[0])
                cross_y, cross_z = previous_puck_xyz[1:] + fraction * (disk[1:3] - previous_puck_xyz[1:])
                if abs(cross_y) <= GOAL_HALF_WIDTH and .097 < cross_z < .132:
                    self.scores[scorer] += 1
                    self.next_server = "Franka" if scorer == 0 else "player"
                    self.phase = "goal"
                    self.notice = "You score!" if scorer == 0 else "Franka scores!"
                    return
            self._dead_ball("Out past the end rail")
            return
        if z > FLYOUT_Z or z < .088 or abs(y) > OUTER_RAIL_Y:
            self._dead_ball("Puck flew off the rink")
            return
        inaccessible = (x < PLAYER_MIN[0] - .055 or abs(y) > .224 or z > .132) and not any(touch)
        self.quiet_steps = self.quiet_steps+1 if inaccessible and np.linalg.norm(speed[:2]) < .018 else 0
        if self.quiet_steps >= 3/DT:
            self._dead_ball("Puck stuck out of reach")
