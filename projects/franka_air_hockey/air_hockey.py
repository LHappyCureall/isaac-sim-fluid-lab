"""Franka air-hockey feasibility study. Run with Isaac Sim python.bat."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True, help="A new output directory")
parser.add_argument("--case", choices=["left", "center", "right", "control"], required=True)
args=parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"disable_viewport_updates":True,"extra_args":[
    "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
    "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
import math
import traceback
import numpy as np
import omni.usd
import omni.physics.tensors as tensors
from isaacsim.core.api import World
from pxr import Gf, Usd, PhysxSchema, UsdGeom as G, UsdPhysics as P, UsdShade
from scipy.spatial.transform import Rotation
from panda_ik import ik, qhome, joint_names, vel, fk

DT=1/240
TOOL=.155
ARM_ASSET = Path(os.environ.get("HOCKEY_FRANKA_USD", Path(__file__).resolve().parents[2] / "assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda"))
CONDITIONS={"left":(-.074,.026,-.30), "center":(0.,0.,-.33), "right":(.078,-.028,-.35),"control":(0.,0.,-.33)}
TOP=.10
PADDLE_Z=.112
RETURN_X=.565

def simulate():
    world=World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60,backend="numpy",device="cpu")
    s=omni.usd.get_context().get_stage()
    robot=G.Xform.Define(s,"/World/Franka").GetPrim()
    if not ARM_ASSET.is_file():raise FileNotFoundError(ARM_ASSET)
    robot.GetReferences().AddReference(ARM_ASSET.as_posix())
    by_name={p.GetName():p for p in Usd.PrimRange(robot) if p.GetName().startswith("panda_")}
    hand=by_name["panda_hand"]
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(P.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
    art=PhysxSchema.PhysxArticulationAPI.Apply(by_name["panda_link0"])
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(32)
    art.CreateSolverVelocityIterationCountAttr(8)
    for i,name in enumerate(joint_names):
        angular=i<7
        drive=P.DriveAPI.Apply(by_name[name],"angular" if angular else "linear")
        conv=180/math.pi if angular else 1.
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr((2200 if i<4 else 900)/conv if angular else 1300.)
        drive.CreateDampingAttr((100 if i<4 else 35)/conv if angular else 18.)
        drive.CreateMaxForceAttr([87,87,87,87,12,12,12,40,40][i])
    mat=UsdShade.Material.Define(s,"/World/AirTableMaterial")
    m=P.MaterialAPI.Apply(mat.GetPrim())
    m.CreateStaticFrictionAttr(.009)
    m.CreateDynamicFrictionAttr(.006)
    m.CreateRestitutionAttr(.60)
    def collider(prim):
        P.CollisionAPI.Apply(prim)
        c=PhysxSchema.PhysxCollisionAPI.Apply(prim)
        c.CreateRestOffsetAttr(0)
        c.CreateContactOffsetAttr(.0007)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,materialPurpose="physics")
    board=G.Cube.Define(s,"/World/Table")
    board.CreateSizeAttr(1.)
    board.AddTranslateOp().Set(Gf.Vec3d(.54,0,TOP-.0175))
    board.AddScaleOp().Set(Gf.Vec3f(.66,.45,.035))
    collider(board.GetPrim())
    def cylinder(path,radius,height,pos):
        g=G.Cylinder.Define(s,path)
        g.CreateRadiusAttr(radius)
        g.CreateHeightAttr(height)
        g.AddTranslateOp().Set(Gf.Vec3d(*pos))
        collider(g.GetPrim())
        return g
    paddle=cylinder(hand.GetPath().AppendChild("Mallet"),.033,.018,(0,0,TOOL))
    y0,vy0,vx0=CONDITIONS[args.case]
    puck=cylinder("/World/Puck",.022,.012,(.668,y0,TOP+.0062))
    P.RigidBodyAPI.Apply(puck.GetPrim())
    P.MassAPI.Apply(puck.GetPrim()).CreateMassAttr(.022)
    PhysxSchema.PhysxRigidBodyAPI.Apply(puck.GetPrim()).CreateSleepThresholdAttr(0.)
    PhysxSchema.PhysxContactReportAPI.Apply(puck.GetPrim()).CreateThresholdAttr(0.)
    world.reset()
    sim=tensors.create_simulation_view("numpy",stage_id=omni.usd.get_context().get_stage_id(),backend="physx")
    sim.set_subspace_roots("/")
    arm=sim.create_articulation_view(str(by_name["panda_link0"].GetPath()))
    body=sim.create_rigid_body_view("/World/Puck")
    sensor=sim.create_rigid_contact_view("/World/Puck",[str(hand.GetPath())])
    print("VIEW",arm.count,body.count,sensor.sensor_count,sensor.filter_count,flush=True)
    assert arm.count==body.count==sensor.sensor_count==sensor.filter_count==1
    names=list(arm.shared_metatype.link_names)
    palm=names.index("panda_hand")
    order=[list(arm.shared_metatype.dof_names).index(n) for n in joint_names]
    indices=np.array([0],np.uint32)
    initial_y=.13 if args.case=="control" else 0.
    target=np.array([.387,initial_y,PADDLE_Z])
    q=qhome.copy()
    for _ in range(15):q=ik(q,target,0,TOOL)
    q[7:]=.012
    dest=arm.get_dof_positions().copy()
    dest[0,order]=q
    arm.set_dof_positions(dest,indices)
    arm.set_dof_velocities(np.zeros_like(dest),indices)
    arm.set_dof_position_targets(dest,indices)
    for _ in range(90):world.step(render=False)
    def mallet(links):
        pose=links[palm]
        return pose[:3]+Rotation.from_quat(pose[3:]).as_matrix()[:,2]*TOOL
    start=mallet(arm.get_link_transforms()[0])
    print("MALLET", start, target, "PUCK",body.get_transforms(),flush=True)
    if np.linalg.norm(start-target)>.015:raise RuntimeError("Paddle FK/reset mismatch")
    launch=body.get_transforms()[0]
    if abs(launch[2]-TOP-.006)>.002:raise RuntimeError("Puck is not resting on table")
    body.set_velocities(np.array([[vx0,vy0,0,0,0,0]],np.float32),indices)
    rows=[]; track=[]; phase_start=None; aim=initial_y
    previous=None
    for i in range(480):
        t=i*DT
        state=body.get_transforms()[0]
        if i%4==0 and args.case!="control":
            if previous is not None and phase_start is None:
                velocity=(state[:2]-previous)/(4*DT)
                if velocity[0]<-.035:
                    eta=(.45-state[0])/velocity[0]
                    aim=float(np.clip(state[1]+max(0.,eta)*velocity[1],-.15,.15))
                    if eta<=.145:phase_start=t
            previous=state[:2].copy()
            hit_phase=0. if phase_start is None else np.clip((t-phase_start)/.30,0.,1.)
            blend=hit_phase**2*(3.-2.*hit_phase)
            target=np.array([.387+.105*blend,aim,PADDLE_Z])
            ref=ik(q,target,0.,TOOL)
            q+=np.clip(ref-q,-vel*4*DT*.8,vel*4*DT*.8)
            q[7:]=.012
            dest[0,order]=q
            arm.set_dof_position_targets(dest,indices)
        world.step(render=False)
        linkposes=arm.get_link_transforms()[0].copy()
        xyz=mallet(linkposes)
        disk=body.get_transforms()[0].copy()
        velocity=body.get_velocities()[0].copy()
        f=float(np.linalg.norm(sensor.get_contact_force_matrix(DT).reshape(-1,3).sum(axis=0)))
        row=[i+1,(i+1)*DT,*xyz,*disk[:3],*velocity[:3],f]
        if not np.isfinite(row).all():raise ValueError("Non-finite physics")
        rows.append(row)
        if i%8==0 or i==479:track.append((i+1,linkposes,disk))
        # End after recorded return or after leaving the playable surface on a miss.
        if (disk[0]>RETURN_X and velocity[0]>.05 and any(r[-1]>.01 for r in rows)) or disk[0]<.25:
            if track[-1][0]!=i+1:track.append((i+1,linkposes,disk))
            break
    with (args.out/"trace.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow("step,t,mallet_x,mallet_y,mallet_z,puck_x,puck_y,puck_z,vx,vy,vz,mallet_contact_n".split(","))
        writer.writerows(rows)
    arr=np.array(rows)
    contact=np.flatnonzero(arr[:,-1]>.01)
    hit=int(contact[0]) if len(contact) else None
    returned=hit is not None and np.any((arr[hit:,5]>=RETURN_X)&(arr[hit:,8]>.05))
    on_surface=np.all((np.abs(arr[:,6])<.203)&(np.abs(arr[:,7]-.106)<.004))
    result={"case":args.case,"launch_vx_m_s":vx0,"launch_vy_m_s":vy0,"launch_y_m":y0,
            "contact":hit is not None,"first_contact_s":None if hit is None else float(arr[hit,1]),
            "returned_across_x_565mm":bool(returned),"on_table":bool(on_surface),
            "passed_return":bool(returned and on_surface),"outgoing_peak_vx_m_s":float(arr[hit:,8].max()) if hit is not None else None,
            "recorded_s":float(arr[-1,1]),"step_hz":240,"measured_observation_hz":60,
            "prelaunch_settle_s":90*DT,"control_parked":args.case=="control"}
    np.savez_compressed(args.out/"poses.npz",frames=[v[0] for v in track],links=np.array([v[1] for v in track]),
                        puck=np.array([v[2] for v in track]),link_names=np.array(names))
    (args.out/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("HOCKEY_RESULT",json.dumps(result),flush=True)

try:simulate()
except BaseException:
    (args.out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
app.close()
