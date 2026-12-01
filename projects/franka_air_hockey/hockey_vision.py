"""Camera-only aiming, with separate capture and control rates."""
from collections import deque
import json

import numpy as np
from hockey_match import Match, DT
from hockey_camera import OverheadRGB
from hockey_track_fit import fit_motion


class VisionMatch(Match):
    rail_defense_enabled = False

    def __init__(self):
        self.matrix = None
        self.lead = .15
        self.detector = None
        super().__init__()
        self.detector = OverheadRGB(self)

    @classmethod
    def from_checkpoint(cls,path):
        config = json.loads(path.read_text("utf8"))
        if config["schema"]!="hockey_rgb_intercept_v1":
            raise ValueError("Unsupported vision policy")
        game = cls()
        game.matrix = np.asarray(config["pixel_to_xy"],dtype=float)
        game.lead = float(config["lead_s"])
        if game.matrix.shape!=(3,2) or not np.isfinite(game.matrix).all() or not .05<=game.lead<=.30:
            raise ValueError("Invalid camera calibration or lead")
        return game

    def ready(self):
        super().ready()
        self.seen=deque(maxlen=4)
        self.observation=None
        self.sample_tick=None
        self.tracking_status="RGB: waiting for puck"
        self.last_plan=None

    def _robot_observation(self):
        tick=self.round_steps
        if tick%8:
            return None
        pix=self.detector.capture()
        self.sample_tick=tick
        self.observation=None if pix is None else np.append(pix,1.)@self.matrix
        return self.observation

    def _robot(self, observed):
        tick=self.round_steps
        if observed is not None:
            if self.seen and (tick-self.seen[-1][0] > 24 or
                              np.linalg.norm(observed-self.seen[-1][1]) > 2.6*DT*(tick-self.seen[-1][0])+.006):
                self.seen.clear()
            self.seen.append((tick,observed.copy()))
            self.tracking_status="RGB: tracking"
        elif self.sample_tick==tick:
            self.tracking_status="RGB: puck hidden"
        if self.seen and tick-self.seen[-1][0] > 16:
            self.seen.clear()
            if self.swing_elapsed is None:
                self.aim=0.
        if len(self.seen)>=3 and (self.swing_elapsed is None or self.rail_defense_enabled):
            times=np.array([n for n,_ in self.seen],dtype=float)*DT
            xy=np.array([pt for _,pt in self.seen])
            latest,v=fit_motion(times,xy,tick*DT)
            if self.rail_defense_enabled and self._defend_rail(latest, v):
                return
            if self.swing_elapsed is not None:
                self._move_robot()
                return
            if v[0]<-.055:
                eta=(.451-latest[0])/v[0]
                half=.202
                free=latest[1]+max(0.,eta)*v[1]
                intercept=half-abs((free+half)%(4*half)-2*half)
                self.aim=float(np.clip(intercept,-.176,.176))
                self.last_plan=(tick,float(eta),float(intercept))
                if -.10<eta<=self.lead:
                    self._start_stroke(intercept, latest, v)
            elif latest[0]<.49 and abs(v[0])<.055 and observed is not None:
                self.aim=float(np.clip(latest[1],-.176,.176))
                self._start_stroke(float(latest[1]), latest, v)
        elif self.rail_defense_enabled and self._defend_rail(None, None):
            return
        self._move_robot()

    def _start_stroke(self, intercept, xy, velocity):
        self.swing_elapsed = 0.
