"""Use the visible goalie position at serve time to choose a target lane."""
import json
import numpy as np
from scipy import ndimage

from hockey_learning import ACTIONS
from hockey_tactics import TacticalMatch
from hockey_match import TOOL
from panda_ik import fk

GUARDS = ("serve_guard_left", "serve_guard_right")


def guard_side(rgb, matrix):
    if rgb is None:
        return None
    r,g,b=np.moveaxis(rgb[:,:,:3].astype(np.float32),-1,0)
    orange=(r>135)&(g<.86*r)&(b<.65*r)
    labels,_=ndimage.label(orange)
    candidates=[]
    for i,box in enumerate(ndimage.find_objects(labels),1):
        if box is None:
            continue
        ys,xs=np.where(labels[box]==i)
        if len(xs)<60:
            continue
        px=[box[1].start+np.median(xs),box[0].start+np.median(ys),1.]
        x,y=np.asarray(px)@matrix
        if .565<x<.836 and abs(y)<.204:
            candidates.append((len(xs),float(y)))
    return max(candidates)[1] if candidates else None


def load_guard(path):
    d=json.loads(path.read_text("utf8"))
    if d["schema"]!="hockey_goalie_serve_v1" or set(d["defaults"])!=set(GUARDS) or any(a not in ACTIONS for a in d["defaults"].values()):
        raise ValueError("Invalid serve lanes")
    return d["defaults"]


class GuardMatch(TacticalMatch):
    def point_context(self, intercept):
        ctx=super().point_context(intercept)
        if ctx!="serve":
            return ctx
        y=guard_side(self.detector.rgb,self.matrix)
        self._event("guard_observation",rgb_guard_y_m=y)
        if y is None or abs(y)<.012:
            return ctx
        return GUARDS[int(y>0)]


class RailGuardMatch(GuardMatch):
    """Playable opponent that can clear a puck from its own side rails."""
    rail_defense_enabled = True

    def ready(self):
        super().ready()
        self.rail_mode = None
        self.rail_target = None

    def _rail_move(self, mode, x, y):
        if mode != self.rail_mode:
            self._event("rail_defense", mode=mode, target_xy=[float(x), float(y)])
        self.rail_mode = mode
        self.rail_target = (x, y)
        self.tracking_status = f"Rail defense: {mode}"
        self._drive_robot(x, y)
        return True

    def _defend_rail(self, xy, velocity):
        if xy is None:
            if self.rail_mode is None:
                return False
            # A mallet can hide the disk from above. First hold, then move
            # laterally off the rail at the same depth to uncover it.
            tx, ty = self.rail_target
            if self.round_steps - self.last_rail_observation > 40:
                return self._rail_move("uncover", tx, np.clip(ty, -.085, .085))
            return self._rail_move("waiting", tx, ty)
        x, y = xy
        vx, vy = velocity
        eta = np.clip((.40-x)/vx, 0., .50) if vx < -.06 else 0.
        half = .202
        intercept = half - abs((y + eta*vy + half) % (4*half) - 2*half)
        approaching = vx < -.06 and .39 < x < .75 and abs(intercept) >= .155
        deep = x <= .46 and abs(y) >= .135
        if not (approaching or deep or (self.rail_mode and x < .455 and abs(y) >= .095)):
            self.rail_mode = self.rail_target = None
            return False

        self.swing_elapsed = None
        self.last_rail_observation = self.seen[-1][0]
        # Proprioception for the mallet; puck position and velocity come from RGB.
        q = self.arm.get_dof_positions()[0, self.order]
        hand = fk(q)[0]["panda_hand"]
        mx, my = (hand[:3, 3] + TOOL*hand[:3, 2])[:2]
        aim = float(np.clip(intercept + np.sign(intercept)*.004, -.186, .186))
        if self.rail_mode == "clear" and self.round_steps < self.clear_until and x > mx + .012:
            tx, ty = self.rail_target
            return self._rail_move("clear", min(.49, tx + .75/60), ty)

        # No room for both puck and mallet behind the end rail. Cover the post
        # from the inside instead of sweeping through the puck toward our goal.
        if x < .296:
            return self._rail_move("cover post", .263, np.clip(y, -.087, .087))
        behind = float(np.clip(x - .084, .263, .345))
        gap = x - mx
        if .032 < gap < .125 and abs(my - aim) < .027 and vx < .25:
            self.clear_until = self.round_steps + 80
            return self._rail_move("clear", mx + .75/60, aim)
        if mx > behind + .018 and gap < .052:
            inside = np.clip(y, -.083, .083)
            if abs(my-y) < .065:
                return self._rail_move("move aside", max(mx, x + .048), inside)
            return self._rail_move("get behind", behind, inside)
        return self._rail_move("line up", behind, aim)
