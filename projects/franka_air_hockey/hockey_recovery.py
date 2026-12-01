"""Camera-guided rear-puck retrieval for the playable RGB opponent."""
import numpy as np

from hockey_camera import find_puck
from hockey_guard import RailGuardMatch
from hockey_match import DT, HEIGHT, TOOL
from panda_ik import fk, ik, vel


class GoalCamera:
    """An oblique view of the blue half, used when the overhead view is occluded."""

    def __init__(self, world):
        import omni.usd
        from pxr import Gf, UsdGeom
        from isaacsim.sensors.experimental.rtx import CameraSensor

        eye = (.41, -.68, .83)
        aim = (.38, .0, .112)
        stage = omni.usd.get_context().get_stage()
        camera = UsdGeom.Camera.Define(stage, "/World/HockeyGoalCamera")
        camera.CreateHorizontalApertureAttr(20.)
        camera.CreateVerticalApertureAttr(15.)
        camera.CreateFocalLengthAttr(21.)
        camera.CreateClippingRangeAttr((.02, 3.))
        pose = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1)).GetInverse()
        camera.MakeMatrixXform().Set(pose)
        self.eye = np.array(eye)
        self.forward = np.array(aim) - self.eye
        self.forward /= np.linalg.norm(self.forward)
        self.right = np.cross(self.forward, (0., 0., 1.))
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.forward)
        self.sensor = CameraSensor(str(camera.GetPath()), resolution=(360, 480), annotators=["rgb"])
        v, u = np.indices((360, 480))
        rays = (self.forward + self.right*((u + .5 - 240)/504)[..., None]
                - self.up*((v + .5 - 180)/504)[..., None])
        plane = self.eye + rays*((.112-self.eye[2])/rays[:, :, 2:3])
        self.blue_half = (plane[:, :, 0] < .565) & (plane[:, :, 0] > .18) & (abs(plane[:, :, 1]) < .24)
        for _ in range(8):
            world.render()

    def position(self):
        data, _ = self.sensor.get_data("rgb")
        if data is None:
            return None
        rgb = data.numpy()
        # Exclude the orange striker before choosing a yellow component.
        pixel = find_puck(np.where(self.blue_half[:, :, None], rgb, 0))
        if pixel is None:
            return None
        h, w = rgb.shape[:2]
        u, v = pixel + .5
        ray = self.forward + self.right*((u-w/2)/(w*21/20)) - self.up*((v-h/2)/(h*21/15))
        xy = (self.eye + ray*((.112-self.eye[2])/ray[2]))[:2]
        if .208 < xy[0] < .545 and abs(xy[1]) < .212:
            return xy
        return None


class RescueMatch(RailGuardMatch):
    def __init__(self):
        super().__init__()
        self.goal_camera = GoalCamera(self.world)

    def ready(self):
        super().ready()
        self.rescue_mode = None
        self.last_rear = None
        self.bypass_side = 0
        self.stroke_end = 0

    def _robot_observation(self):
        xy = super()._robot_observation()
        if self.sample_tick == self.round_steps and (xy is None or xy[0] > .55):
            # Lighting on the orange paddle can also meet the overhead yellow
            # threshold. A near-goal detection in the cropped second view wins.
            nearby = self.goal_camera.position()
            if nearby is not None:
                self.observation = nearby
                return nearby
        return xy

    def _rescue_move(self, mode, x, y):
        if mode != self.rescue_mode:
            self._event("rear_rescue", mode=mode, target_xy=[float(x), float(y)])
        self.rescue_mode = mode
        self.tracking_status = f"Rear rescue: {mode}"
        # Interpolate in table coordinates. Clipping each joint independently
        # on a large IK step can lift the striker over the puck on the way back.
        hand = fk(self.q)[0]["panda_hand"]
        tip = (hand[:3, 3] + TOOL*hand[:3, 2])[:2]
        delta = np.array([x, np.clip(y, -.186, .186)]) - tip
        speed = .92 if "clear" in mode else .52
        step = tip + delta * min(1., speed*4*DT / max(np.linalg.norm(delta), 1.e-6))
        ref = ik(self.q, np.array([*step, HEIGHT]), 0., TOOL)
        dq = ref[:7] - self.q[:7]
        self.q[:7] += dq / max(1., np.max(abs(dq)/(vel[:7]*4*DT*.8)))
        self.q[7:] = .012
        self.targets[0, self.order] = self.q
        self.arm.set_dof_position_targets(self.targets, self.index)
        return True

    def _defend_rail(self, xy, velocity):
        # A single fresh sighting suffices to veto a retract. A velocity fit
        # takes three sightings and is only needed for lead compensation.
        fitted = xy is not None
        if not fitted and self.seen:
            xy = self.seen[-1][1]
            velocity = np.zeros(2)
        if xy is None and self.rescue_mode is None:
            return super()._defend_rail(None, None)

        hand = fk(self.arm.get_dof_positions()[0, self.order])[0]["panda_hand"]
        mx, my = (hand[:3, 3] + TOOL*hand[:3, 2])[:2]
        if self.round_steps < self.stroke_end:
            return self._rescue_move("clear", max(mx, self.stroke_target[0]), self.stroke_target[1])
        if xy is None:
            x, y = self.last_rear
            return self._rescue_move("uncover", mx, y + self.bypass_side*.105)
        x, y = xy
        vx, vy = velocity
        if self.rescue_mode is not None and (x > .515 or (x-mx > .065 and vx > .22)):
            self.rescue_mode = None
        if self.rescue_mode is None:
            if x > .50 or x >= mx-.006 or abs(y) >= .135:
                return super()._defend_rail(xy if fitted else None, velocity if fitted else None)
            self.bypass_side = 1 if my >= y else -1
            # Near the base the arm can reach further back off its centerline.
            if x < .36 and .04 < abs(y) < .13:
                self.bypass_side = 1 if y > 0 else -1
            if (self.bypass_side*y) > .108:
                self.bypass_side *= -1
            self.rail_mode = self.rail_target = None
        self.swing_elapsed = None
        self.last_rear = (x, y)
        # Use a short lead for a rolling puck, bounded by reachable rail geometry.
        aim_y = float(np.clip(y + .08*vy, -.186, .186))
        bypass_y = float(np.clip(aim_y + self.bypass_side*.105, -.186, .186))
        behind = max(.246 if abs(aim_y)<.057 else .257, x + min(0., .12*vx) - .079)
        gap = x-mx
        if self.rescue_mode == "clear" and gap > .002 and abs(my-y) < .044:
            return self._rescue_move("clear", min(.508, x+.075), aim_y)
        if gap < (.035 if x < .35 else .061):
            # Go sideways first. A diagonal approach to the bypass waypoint
            # would still clip the back of the disk with the round mallet.
            if (my-y)*self.bypass_side < .075:
                return self._rescue_move("step aside", max(mx, x+.012), bypass_y)
            return self._rescue_move("go around", behind, bypass_y)
        if abs(my-aim_y) > .011:
            return self._rescue_move("line up", behind, aim_y)
        self.stroke_target = (min(.508, x+.086), aim_y)
        self.stroke_end = self.round_steps + 40
        return self._rescue_move("clear", *self.stroke_target)
