"""Use the visible goalie position at serve time to choose a target lane."""
import json
import numpy as np
from scipy import ndimage

from hockey_learning import ACTIONS
from hockey_tactics import TacticalMatch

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
