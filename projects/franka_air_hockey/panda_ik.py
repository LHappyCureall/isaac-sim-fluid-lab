"""Franka URDF geometry and IK shared with the local precision pilots."""
import os
import math
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf

ROOT = Path(os.environ["ISAAC_PATH"])
DESCRIPTION = ROOT / "exts/isaacsim.asset.importer.urdf/data/urdf/robots/franka_description"
URDF = DESCRIPTION / "robots/panda_arm_hand.urdf"
urdf = ET.parse(URDF).getroot()
joints = list(urdf.findall("joint"))
links = {x.get("name"): x for x in urdf.findall("link")}
qhome = np.array([0., -.5, 0., -2.25, 0., 1.75, math.pi/4, .04, .04])
joint_names = [f"panda_joint{i}" for i in range(1,8)] + ["panda_finger_joint1","panda_finger_joint2"]
low = np.array([float(urdf.find(f"joint[@name='{n}']/limit").get("lower")) for n in joint_names])
high = np.array([float(urdf.find(f"joint[@name='{n}']/limit").get("upper")) for n in joint_names])
vel = np.array([float(urdf.find(f"joint[@name='{n}']/limit").get("velocity")) for n in joint_names])


def numbers(text):
    return np.fromstring(text, sep=" ")

def transform(node):
    origin = node.find("origin")
    mat = np.eye(4)
    if origin is not None:
        mat[:3,3] = numbers(origin.get("xyz","0 0 0"))
        mat[:3,:3] = Rotation.from_euler("xyz",numbers(origin.get("rpy","0 0 0"))).as_matrix()
    return mat

def orient(mat):
    x,y,z,w = Rotation.from_matrix(mat).as_quat()
    return Gf.Quatf(float(w),Gf.Vec3f(float(x),float(y),float(z)))

origins = {j.get("name"):transform(j) for j in joints}

def fk(q):
    poses = {"panda_link0":np.eye(4)}
    axes, centers = [], []
    for j in joints:
        name = j.get("name")
        axis = numbers(j.find("axis").get("xyz")) if j.find("axis") is not None else None
        mat = poses[j.find("parent").get("link")] @ origins[name]
        if j.get("type") == "revolute":
            centers.append(mat[:3,3].copy())
            axes.append(mat[:3,:3] @ axis)
            mat[:3,:3] = mat[:3,:3] @ Rotation.from_rotvec(axis*q[len(axes)-1]).as_matrix()
        if j.get("type") == "prismatic":
            mat[:3,3] += mat[:3,:3] @ axis*q[joint_names.index(name)]
        poses[j.find("child").get("link")]=mat
    return poses,np.array(axes),np.array(centers)

def ik(q, xyz, yaw, tip):
    target = Rotation.from_euler("z",yaw).as_matrix() @ np.diag([1.,-1.,-1.])
    estimate=q.copy()
    for _ in range(8):
        poses,axes,pivots=fk(estimate)
        hand=poses["panda_hand"]
        tcp=hand[:3,3]+hand[:3,2]*tip
        error=np.r_[xyz-tcp, Rotation.from_matrix(target@hand[:3,:3].T).as_rotvec()]
        if np.linalg.norm(error)<.00008: break
        jac=np.vstack((np.cross(axes,tcp-pivots).T,axes.T))
        delta=jac.T @ np.linalg.solve(jac@jac.T + .001**2*np.eye(6),error)
        estimate[:7]=np.clip(estimate[:7]+np.clip(delta,-.18,.18),low[:7]+.002,high[:7]-.002)
    return estimate
