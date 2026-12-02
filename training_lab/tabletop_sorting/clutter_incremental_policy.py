"""Candidate wrist direction derived solely from top-camera silhouettes and neighbours."""
import math
import numpy as np


def pick_angle(views,index):
    target=views[index]
    center=np.asarray(target["xy"])
    neighbours=np.array([v["xy"] for i,v in enumerate(views)
                         if i!=index and v["z"]>=target["z"]-.030 and
                         np.linalg.norm(np.asarray(v["xy"])-center)<.095])
    elongation=np.clip((target["shape"][5]-1.1)/.6,0.,1.)
    # Fingers close along the hand Y axis. Align the hand X axis with a long item.
    # Compare the spaces swept by both closing fingers, not only their open endpoints.
    def cost(angle):
        axis=np.array([-math.sin(angle),math.cos(angle)])
        orientation=.65*elongation*math.sin(angle-target["major_yaw"])**2
        collision=0.
        if len(neighbours):
            rel=neighbours-center
            along=np.abs(rel@axis)
            across=np.abs(rel@np.array([axis[1],-axis[0]]))
            distance=np.hypot(across,np.maximum.reduce([.012-along,along-.053,np.zeros_like(along)]))
            collision=np.maximum(0.,(.034-distance)/.034).sum()
        return orientation+1.6*collision+.07*abs(angle)
    return min([0.,-.48,.48,-.75,.75],key=cost)
