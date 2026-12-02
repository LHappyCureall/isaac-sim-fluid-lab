"""RGB emergency block for goal-bound fast pucks, layered over rear retrieval."""
import numpy as np

from hockey_match import DT, END_LINES, GOAL_HALF_WIDTH, HEIGHT, TOOL
from hockey_recovery import RescueMatch
from panda_ik import fk, ik, vel


class FastDefenseMatch(RescueMatch):
    # Calibrate only the activation horizon, in seconds, on paired physical shots.
    fast_horizon_s = .45

    def ready(self):
        super().ready()
        self.fast_target = None
        self.last_fast_tick = -100

    def _cover(self, x, y):
        if self.fast_target is None:
            self._event("fast_defense", mode="block", target_xy=[float(x),float(y)])
        self.fast_target = (float(x), float(y))
        self.swing_elapsed = None
        self.rescue_mode = None
        self.stroke_end = 0
        self.rail_mode = self.rail_target = None
        self.tracking_status = "Fast defense: block"
        hand = fk(self.q)[0]["panda_hand"]
        tip = (hand[:3,3]+TOOL*hand[:3,2])[:2]
        move = np.array([x,y])-tip
        waypoint = tip + move*min(1., .95*4*DT/max(np.linalg.norm(move),1.e-8))
        ref = ik(self.q, np.array([*waypoint,HEIGHT]), 0., TOOL)
        delta = ref[:7] - self.q[:7]
        self.q[:7] += delta/max(1.,np.max(abs(delta)/(.8*vel[:7]*4*DT)))
        self.q[7:] = .012
        self.targets[0,self.order] = self.q
        self.arm.set_dof_position_targets(self.targets,self.index)
        return True

    def _defend_rail(self, xy, velocity):
        measured = velocity
        position = xy
        if position is None and len(self.seen) >= 2:
            (t0,p0),(t1,p1) = list(self.seen)[-2:]
            if 0 < t1-t0 <= 16 and self.round_steps-t1 <= 4:
                measured = (p1-p0)/((t1-t0)*DT)
                position = p1 + (self.round_steps-t1)*DT*measured
        if position is not None and measured[0] < -.245:
            x,y = position
            vx,vy = measured
            eta = (END_LINES[0]-x)/vx
            goal_y = y + vy*eta
            if .218 < x < .73 and 0 < eta <= self.fast_horizon_s and abs(goal_y) < GOAL_HALF_WIDTH-.005:
                hand = fk(self.arm.get_dof_positions()[0,self.order])[0]["panda_hand"]
                mx,my = (hand[:3,3]+TOOL*hand[:3,2])[:2]
                # Intercept an approaching disk at the current depth when there
                # is time. If it can beat the mallet, cut diagonally to a deeper
                # intercept and keep the mallet on the projected scoring line.
                # Choose the shallowest block the mallet can reach with a
                # margin for its round face and the servo response delay.
                tx = .268
                for depth in (.39, .36, .33, .30):
                    if depth > mx+.015 or depth > x-.012:
                        continue
                    flight = (x-depth)/-vx
                    line_y = y+vy*flight
                    distance = np.hypot(mx-depth, my-line_y)
                    if max(0., distance-.031)/.7 + .035 <= flight:
                        tx = depth
                        break
                ty = float(np.clip(y + vy*max(0.,(tx-x)/vx),-.101,.101))
                self.last_fast_tick = self.round_steps
                return self._cover(tx,ty)
        # Briefly hold the last target through an occluded incoming disk.
        if position is None and self.fast_target is not None and self.round_steps-self.last_fast_tick <= 16:
            return self._cover(*self.fast_target)
        self.fast_target = None
        return super()._defend_rail(xy,velocity)
