"""Goal-directed strokes built on the overhead RGB interceptor."""
import math
import numpy as np

from hockey_vision import VisionMatch
from hockey_match import DT, position
from hockey_learning import ACTIONS, BASE, CONTEXTS, HumanJournal, PointLearner, context


class TacticalMatch(VisionMatch):
    def __init__(self):
        self.defaults = dict.fromkeys(CONTEXTS, BASE)
        self.learner = None
        self.journal = None
        self.point_open = False
        self.point_number = 0
        self.match_number = 0
        self.last_point = None
        super().__init__()

    def configure(self, defaults, human_dir=None):
        self.defaults = defaults.copy()
        if human_dir is not None:
            self.learner = PointLearner(defaults)
            self.journal = HumanJournal(human_dir, self.learner)
            self._event("session_start",schema=1,physics_hz=240,camera_hz=30,
                        lead_s=self.lead,initial_tactics=dict(defaults))

    def ready(self):
        self.finish_point("aborted")
        super().ready()

    def restart(self):
        self.finish_point("aborted")
        self.match_number += 1
        super().restart()
        self._event("new_match")

    def serve(self):
        if self.phase not in ("ready","goal","dead"):
            return
        super().serve()
        self.point_open = True
        self.point_number += 1
        self.server = "player"
        self.action = self.ctx = self.reason = None
        self.stroke_seconds = .29
        self.swings = 0
        self.outgoing = []
        self.impacts = []
        self.current_impact = None
        self.returned = False
        self.measure_at = None
        self.score_start = self.scores.copy()
        self._event("point_start",score=self.score_start)

    def robot_serve(self, y=0.):
        if self.phase not in ("ready","goal","dead"):
            return
        self.serve()
        self.server = "Franka"
        # Face-off placement only. The stationary puck must be struck physically.
        self.puck.set_transforms(position(.450,float(y),.1062), self.index)
        self.puck.set_velocities(np.zeros((1,6),np.float32), self.index)
        self.notice = "Franka serves. Defend with the orange paddle."
        self._event("robot_faceoff",y=float(y))

    def _event(self, name, **fields):
        if self.journal is not None:
            self.journal.event(self.point_number,self.round_steps,name,match=self.match_number,**fields)

    def point_context(self, intercept):
        return context(self.server, self.swings == 0, intercept)

    def _start_stroke(self, intercept, xy, velocity):
        if self.action is None:
            self.ctx = self.point_context(intercept)
            if self.learner is None:
                self.action, self.reason = self.defaults[self.ctx], "fixed"
            else:
                self.action, self.reason = self.learner.select(self.ctx)
        target, self.stroke_seconds = ACTIONS[self.action]
        # Offset the round striker behind the contact normal toward the target.
        if target is not None:
            slope = (target - intercept) / (.862 - .451)
            offset = -.052 * slope / math.hypot(1., slope)
            self.aim = float(np.clip(intercept + offset, -.176, .176))
        self.swings += 1
        self._event("swing", action=self.action, context=self.ctx, selection=self.reason,
                    target_y_m=target, forward_s=self.stroke_seconds, aim_y_m=self.aim,
                    rgb_puck_xy=xy.tolist(), rgb_velocity_xy=velocity.tolist(), lead_s=self.lead)
        super()._start_stroke(intercept,xy,velocity)

    def step(self, forward=0, side=0):
        if self.phase != "live":
            return
        hits = self.hit_counts.copy()
        super().step(forward,side)
        if self.dead_reason == "Invalid puck state":
            self.finish_point("dead")
            return
        if self.journal:
            force = self.robot_contact_force_n
            if force > .01:
                if self.current_impact is None:
                    self.current_impact = {"start_tick": self.round_steps, "peak_normal_n": 0., "normal_impulse_ns": 0.}
                self.current_impact["peak_normal_n"] = max(self.current_impact["peak_normal_n"],force)
                self.current_impact["normal_impulse_ns"] += force*DT
            elif self.current_impact:
                self._end_impact()
        if self.journal and self.round_steps % 12 == 1:
            self._event("sample", player_axes=[int(forward),int(side)], player_xy=self.player_xy.tolist(),
                        rgb_xy=None if self.observation is None else self.observation.tolist(),
                        rgb_tick=self.sample_tick)
        if hits != self.hit_counts:
            self._event("contact",counts=self.hit_counts.copy(),referee_velocity_xy=self.puck.get_velocities()[0,:2].tolist())
            if hits[1] != self.hit_counts[1]:
                self.measure_at = self.round_steps + 2
        if self.measure_at == self.round_steps:
            self.measure_at = None
            v = self.puck.get_velocities()[0,:2].tolist()
            self.outgoing.append(v)
            self._event("after_robot_contact",referee_velocity_xy=v, speed_m_s=math.hypot(*v),
                        angle_deg=math.degrees(math.atan2(v[1],v[0])))
        if self.hit_counts[1] and not self.returned:
            self.returned = bool(self.puck.get_transforms()[0,0] >= .565 and self.puck.get_velocities()[0,0] > .05)
        if self.phase=="goal":
            self.finish_point("win" if self.scores[1]>self.score_start[1] else "loss")
        elif self.phase=="dead":
            self.finish_point("dead")

    def _end_impact(self):
        self.impacts.append(self.current_impact)
        self._event("impact",**self.current_impact)
        self.current_impact = None

    def finish_point(self, outcome):
        if not self.point_open:
            return
        if self.current_impact:
            self._end_impact()
        row = dict(schema=1,match=self.match_number,point=self.point_number,opponent="human" if self.journal else "scripted",
                   server=self.server,context=self.ctx,action=self.action,selection=self.reason,outcome=outcome,
                   score_start=self.score_start,score_end=self.scores.copy(),ticks=self.round_steps,
                   physics_s=self.round_steps*DT,swings=self.swings,contacts=self.hit_counts.copy(),
                   returned=self.returned,outgoing_velocity_xy_m_s=self.outgoing,impacts=self.impacts)
        if outcome == "dead":
            row["dead_reason"] = self.dead_reason
        self.point_open = False
        self.last_point = row
        if self.journal:
            self._event("point_end",outcome=outcome)
            self.journal.finish(row)
            self.learner.observe(row)

    def close_recording(self):
        self.finish_point("aborted")
        if self.journal:
            self.journal.close()
            self.journal = None
