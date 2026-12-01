"""Headless Franka contact pilots. Run with the Isaac Sim python.bat launcher."""
import argparse
import json
import math
import os
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=["rack", "surface", "edge"], required=True)
parser.add_argument("--case", type=int, choices=[0, 1, 2], required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--probe", choices=["spring", "rigid"], default="spring")
parser.add_argument("--wait-contact", action="store_true", help="Use the settling gate with a rigid probe as a control")
parser.add_argument("--edge-calibration", type=Path, help="Frozen bias and three additional test conditions")
parser.add_argument("--record-scene", action="store_true", help="Export a measured USD timeline for this case")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "hide_ui": True, "disable_viewport_updates": True,
                     "extra_args": ["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                                    "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
import numpy as np
import omni.usd
import omni.physics.tensors as tensors
from scipy.spatial.transform import Rotation
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt
from isaacsim.core.api import World

DT = 1 / 240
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
rows = []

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

def mesh_stl(stage, path, file):
    packed=np.dtype([("normal","<f4",(3,)),("v","<f4",(3,3)),("flag","<u2")])
    flat=np.frombuffer(file.read_bytes()[84:],dtype=packed)["v"].reshape(-1,3)
    verts,ind=np.unique(flat,axis=0,return_inverse=True)
    shape=UsdGeom.Mesh.Define(stage,path)
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
    shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(ind.astype(np.int32).ravel()))
    shape.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(ind)//3,3,np.int32)))
    shape.CreateSubdivisionSchemeAttr("none")
    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
    return shape

def run():
    world=World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60, backend="numpy",device="cpu")
    stage=omni.usd.get_context().get_stage()
    mat=UsdShade.Material.Define(stage,"/World/ContactMaterial")
    surf=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    surf.CreateStaticFrictionAttr(1.0)
    surf.CreateDynamicFrictionAttr(.8)
    surf.CreateRestitutionAttr(0.)
    def collide(prim):
        UsdPhysics.CollisionAPI.Apply(prim)
        cfg=PhysxSchema.PhysxCollisionAPI.Apply(prim)
        cfg.CreateContactOffsetAttr(.0006)
        cfg.CreateRestOffsetAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,materialPurpose="physics")
    def box(path, p, size, dynamic=False, roll=0., yaw=0.):
        shape=UsdGeom.Cube.Define(stage,path)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*p))
        shape.AddOrientOp().Set(orient(Rotation.from_euler("xyz",[0,roll,yaw]).as_matrix()))
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        collide(shape.GetPrim())
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(shape.GetPrim())
            UsdPhysics.MassAPI.Apply(shape.GetPrim()).CreateMassAttr(.045)
        return shape
    poses,_,_=fk(qhome)
    base="/World/Panda/"
    UsdGeom.Xform.Define(stage,"/World/Panda")
    for name, link in links.items():
        body=UsdGeom.Xform.Define(stage,base+name)
        M=poses[name]
        body.AddTranslateOp().Set(Gf.Vec3d(*M[:3,3]))
        body.AddOrientOp().Set(orient(M[:3,:3]))
        prim=body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
        inertia=link.find("inertial")
        mass=UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(float(inertia.find("mass").get("value")) if inertia is not None else .002)
        if inertia is not None:
            tensor=inertia.find("inertia")
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(tensor.get(k)) for k in ("ixx","iyy","izz")]))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*transform(inertia)[:3,3]))
        c=link.find("collision")
        if c is not None:
            path=DESCRIPTION/c.find("geometry/mesh").get("filename").split("franka_description/")[-1]
            mesh=mesh_stl(stage,base+name+"/Hull",path)
            mesh.AddOrientOp().Set(orient(transform(c)[:3,:3]))
            collide(mesh.GetPrim())
    rootbody=stage.GetPrimAtPath(base+"panda_link0")
    UsdPhysics.ArticulationRootAPI.Apply(rootbody)
    art=PhysxSchema.PhysxArticulationAPI.Apply(rootbody)
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(32)
    art.CreateSolverVelocityIterationCountAttr(8)
    rootj=UsdPhysics.FixedJoint.Define(stage,"/World/Joints/Base")
    rootj.CreateBody1Rel().SetTargets([rootbody.GetPath()])
    for j in joints:
        name=j.get("name")
        kind=j.get("type")
        cls={"fixed":UsdPhysics.FixedJoint,"revolute":UsdPhysics.RevoluteJoint,"prismatic":UsdPhysics.PrismaticJoint}[kind]
        joint=cls.Define(stage,"/World/Joints/"+name)
        joint.CreateBody0Rel().SetTargets([base+j.find("parent").get("link")])
        joint.CreateBody1Rel().SetTargets([base+j.find("child").get("link")])
        m=origins[name]
        basis=np.eye(3)
        if kind=="prismatic" and name.endswith("2"):
            basis=Rotation.from_euler("x",math.pi).as_matrix()
        joint.CreateLocalPos0Attr(Gf.Vec3f(*m[:3,3]))
        joint.CreateLocalRot0Attr(orient(m[:3,:3]@basis))
        joint.CreateLocalRot1Attr(orient(basis))
        if kind=="fixed":continue
        ix=joint_names.index(name)
        angular=kind=="revolute"
        units=180/math.pi if angular else 1.
        joint.CreateAxisAttr("Z" if angular else "Y")
        joint.CreateLowerLimitAttr(low[ix]*units)
        joint.CreateUpperLimitAttr(high[ix]*units)
        api=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),"angular" if angular else "linear")
        api.CreateTypeAttr("force")
        api.CreateMaxForceAttr(float(j.find("limit").get("effort")))
        api.CreateStiffnessAttr((2200 if ix<4 else 900)/units if angular else 1300.)
        api.CreateDampingAttr((100 if ix<4 else 35)/units if angular else 18.)
        api.CreateTargetPositionAttr(qhome[ix]*units)
    box("/World/Bench",(.47,0.,.075),(.43,.59,.05))
    case=args.case
    pick=np.array([.43+(-.006,0.,.007)[case],-.115+(0.,.005,-.004)[case],.129])
    pick_yaw=np.deg2rad((-6.,0.,6.)[case])
    goal=np.array([.47,.105,.129])
    sample_size=np.array([.030,.024,.044])
    rack_half=sample_size[:2]/2+.003
    plate_angle=np.deg2rad((0.,1.5,-1.5)[case])
    plate_top=.165+(0.,.001,-.001)[case]
    calibration=None
    sweep_speed=.020
    if args.edge_calibration is not None and args.task!="edge":
        raise ValueError("Edge calibration is only defined for a rightward edge search")
    if args.task=="edge":
        plate_angle=0.
        plate_top=.165
        true_edge=(.479,.493,.507)[case]
        if args.edge_calibration is not None:
            calibration=json.loads(args.edge_calibration.read_text("utf8"))
            condition=calibration["fresh_fixtures"][case]
            true_edge=condition["edge_x_mm"]/1000.
            sweep_speed=condition["sweep_mm_s"]/1000.
    if args.task=="rack":
        box("/World/Sample",(pick[0],pick[1],.1222),sample_size,True,yaw=pick_yaw)
        for i,sign in enumerate((-1,1)):
            box("/World/Rack/X"+str(i),(goal[0]+sign*(rack_half[0]+.002),goal[1],.110),
                (.004,2*rack_half[1]+.008,.020))
            box("/World/Rack/Y"+str(i),(goal[0],goal[1]+sign*(rack_half[1]+.002),.110),
                (2*rack_half[0],.004,.020))
    else:
        sensor_path=base+"panda_hand"
        if args.probe=="spring":
            sensor_path=base+"probe_slider"
            holder=UsdGeom.Xform.Define(stage,sensor_path)
            hand=poses["panda_hand"]
            holder.AddTranslateOp().Set(Gf.Vec3d(*(hand[:3,3]+hand[:3,2]*.134)))
            holder.AddOrientOp().Set(orient(hand[:3,:3]))
            UsdPhysics.RigidBodyAPI.Apply(holder.GetPrim())
            PhysxSchema.PhysxRigidBodyAPI.Apply(holder.GetPrim()).CreateDisableGravityAttr(True)
            UsdPhysics.MassAPI.Apply(holder.GetPrim()).CreateMassAttr(.045)
            slider=UsdPhysics.PrismaticJoint.Define(stage,"/World/Joints/tool_spring")
            slider.CreateBody0Rel().SetTargets([base+"panda_hand"])
            slider.CreateBody1Rel().SetTargets([sensor_path])
            slider.CreateLocalPos0Attr(Gf.Vec3f(0.,0.,.134))
            slider.CreateAxisAttr("Z")
            slider.CreateLowerLimitAttr(-.014)
            slider.CreateUpperLimitAttr(.001)
            drive=UsdPhysics.DriveAPI.Apply(slider.GetPrim(),"linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(750.)
            drive.CreateDampingAttr(11.)
            drive.CreateTargetPositionAttr(0.)
            drive.CreateMaxForceAttr(40.)
        tip_ball=UsdGeom.Sphere.Define(stage,sensor_path+"/Probe")
        tip_ball.CreateRadiusAttr(.008)
        tip_ball.AddTranslateOp().Set(Gf.Vec3d(0.,0.,.134 if args.probe=="rigid" else 0.))
        collide(tip_ball.GetPrim())
        panel_start=.385
        panel_end=true_edge if args.task=="edge" else .555
        box("/World/Panel",((panel_start+panel_end)/2,0.,plate_top-.010/math.cos(plate_angle)),
            (panel_end-panel_start,.10,.020),roll=plate_angle)
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(sensor_path)).CreateThresholdAttr(0.)
    world.reset()
    sim=tensors.create_simulation_view("numpy",stage_id=omni.usd.get_context().get_stage_id(),backend="physx")
    sim.set_subspace_roots("/")
    arm=sim.create_articulation_view(base+"panda_link0")
    assert arm.count==1, "Missing Panda articulation"
    meta=arm.shared_metatype
    order=[list(meta.dof_names).index(n) for n in joint_names]
    hand_id=list(meta.link_names).index("panda_hand")
    sample=sim.create_rigid_body_view("/World/Sample") if args.task=="rack" else None
    contact=sim.create_rigid_contact_view(sensor_path,["/World/Panel"]) if args.task!="rack" else None
    ids=np.array([0],dtype=np.uint32)
    targets=arm.get_dof_positions().copy()
    targets[0,order]=qhome
    arm.set_dof_positions(targets,ids)
    arm.set_dof_velocities(np.zeros_like(targets),ids)
    arm.set_dof_position_targets(targets,ids)
    print("INITIAL",args.task,arm.shared_metatype.dof_names,targets,flush=True)
    tip=.103 if args.task=="rack" else .142
    qcmd=qhome.copy()
    normal=np.array([math.sin(plate_angle),0.,math.cos(plate_angle)])
    scene_samples=[]
    def tcp():
        if args.task!="rack" and args.probe=="spring":
            pose=arm.get_link_transforms()[0,list(meta.link_names).index("probe_slider")]
            return pose[:3]+Rotation.from_quat(pose[3:]).as_matrix()[:,2]*.008
        pose=arm.get_link_transforms()[0,hand_id]
        return pose[:3]+Rotation.from_quat(pose[3:]).as_matrix()[:,2]*tip
    def force():
        vector=contact.get_contact_force_matrix(DT).reshape(-1,3).sum(axis=0)
        return abs(float(vector @ normal))
    def step(phase, target, yaw, grip, frame):
        nonlocal qcmd
        if frame%4==0:
            ref=ik(qcmd,target,yaw,tip)
            ref[7:]=grip
            qcmd+=np.clip(ref-qcmd,-vel*(4*DT)*.8,vel*(4*DT)*.8)
        targets[0,order]=qcmd
        arm.set_dof_position_targets(targets,ids)
        world.step(render=False)
        obs={"step":len(rows)+1,"phase":phase,"tcp":tcp().tolist()}
        if sample is not None:
            obs["object_pose"]=sample.get_transforms()[0].tolist()
            obs["object_velocity"]=sample.get_velocities()[0].tolist()
        else:obs["normal_n"]=force()
        if not np.isfinite(obs["tcp"]).all():raise ValueError("Nonfinite articulation")
        rows.append(obs)
        if args.record_scene and (len(rows)%12==0 or len(rows)==1):
            scene_samples.append((len(rows), arm.get_link_transforms()[0].copy(), obs.get("object_pose")))
    def move(phase, start, end, sec, grip, yaw0=0., yaw1=0.):
        n=int(round(sec/DT))
        for i in range(n):
            t=(i+1)/n
            u=t*t*t*(10+t*(-15+6*t))
            step(phase,start+(end-start)*u,yaw0+(yaw1-yaw0)*u,grip,i)
    world.step(render=False)
    home=tcp()
    print("TCP",home,"FK",poses["panda_hand"][:3,3]+poses["panda_hand"][:3,2]*tip,flush=True)
    if np.linalg.norm(home-(poses["panda_hand"][:3,3]+poses["panda_hand"][:3,2]*tip))>.012:
        raise RuntimeError("Measured reset pose disagrees with URDF")
    if sample is not None:
        above=pick+[0,0,.10]
        over=goal+[0,0,.10]
        move("approach",home,above,2.,.04,0,pick_yaw)
        move("descend",above,pick,1.,.04,pick_yaw,pick_yaw)
        move("close",pick,pick,.65,.004,pick_yaw,pick_yaw)
        move("lift",pick,above,1.05,.004,pick_yaw,pick_yaw)
        move("carry",above,over,1.6,.004,pick_yaw,0)
        move("insert",over,goal,1.2,.004)
        move("release",goal,goal,.60,.04)
        move("retreat",goal,over,.85,.04)
        move("rest",over,over,.5,.04)
        final=np.array(rows[-1]["object_pose"])
        rot=Rotation.from_quat(final[3:]).as_matrix()
        footprint=np.abs(rot[:2])@(sample_size/2)
        dxy=np.abs(final[:2]-goal[:2])
        travel=np.array([r["object_pose"][:3] for r in rows if r["phase"]=="carry"])
        speed=max(np.linalg.norm(r["object_velocity"][:3]) for r in rows[-72:])
        end_height=abs(final[2]-.122)
        lift=float(travel[:,2].min()-.122)
        metrics=dict(carry_min_lift_mm=1000*lift,release_xy_error_mm=float(1000*np.linalg.norm(dxy)),
                     seated_z_error_mm=float(1000*end_height),min_side_clearance_mm=float(1000*np.min(rack_half-footprint-dxy)),
                     rest_max_speed_mm_s=float(speed*1000),retreated_mm=float(1000*(tcp()[2]-final[2])))
        passed=(lift>=.070 and np.all(footprint+dxy<rack_half) and end_height<.002 and speed<.005 and tcp()[2]-final[2]>.070)
    elif args.task=="edge":
        x0=.43
        x=x0
        hover=np.array([x,0.,.180])
        move("approach",home,hover,2.,.025)
        z=.180
        filtered=0.
        stable=0
        missing=0
        detected=None
        for phase,limit in (("touch",10.),("search",6.)):
            for i in range(round(limit/DT)):
                filtered=.9*filtered+.1*force()
                z=float(np.clip(z-DT*np.clip(.0015*(3.-filtered),-.012,.010),.154,.184))
                if phase=="search":
                    x=min(.535,x0+sweep_speed*(i+1)*DT)
                step(phase,np.array([x,0.,z]),0.,.025,i)
                raw=rows[-1]["normal_n"]
                if phase=="touch":
                    stable=stable+1 if abs(raw-3.)<=.45 else 0
                    if stable>=48:break
                else:
                    missing=missing+1 if raw<.8 else 0
                    if missing==5:
                        detected=float(tcp()[0])
                        break
            if phase=="touch" and stable<48:break
        here=tcp()
        move("retreat",here,here+[0,0,.034],.65,.025)
        worst=max(r["normal_n"] for r in rows)
        bias=calibration["offset_mm"] if calibration else 0.
        reported=1000*detected-bias if detected is not None else None
        err=abs(reported-1000*true_edge) if reported is not None else None
        metrics=dict(true_edge_x_mm=1000*true_edge,estimated_edge_x_mm=reported,offset_mm=bias,sweep_mm_s=1000*sweep_speed,
                     detected_x_mm=1000*detected if detected is not None else None,
                     absolute_error_mm=err,peak_force_n=worst,contact_confirmed=stable>=48,
                     retreat_height_mm=1000*float(tcp()[2]-here[2]),final_force_n=rows[-1]["normal_n"])
        passed=(stable>=48 and err is not None and err<=5 and worst<=8
                and metrics["retreat_height_mm"]>=30 and metrics["final_force_n"]<.1)
    else:
        x0,x1=.43,.51
        hover=np.array([x0,0.,.180])
        move("approach",home,hover,2.,.025)
        z=.180
        filtered=0.
        ready_samples=0
        ready=False
        gate = args.probe=="spring" or args.wait_contact
        touch_limit=10. if gate else 3.
        for phase,sec in [("touch",touch_limit),("scan",3.),("hold",.4)]:
            n=round(sec/DT)
            for i in range(n):
                t=(i+1)/n
                u=t*t*(3-2*t)
                x=x0 if phase=="touch" else x1 if phase=="hold" else x0+(x1-x0)*u
                filtered=.9*filtered+.1*force()
                z+=np.clip(.0015*(3.-filtered),-.012,.010)*-DT
                z=float(np.clip(z,.15,.184))
                step(phase,np.array([x,0.,z]),0.,.025,i)
                if phase=="touch" and gate:
                    ready_samples=ready_samples+1 if abs(rows[-1]["normal_n"]-3.)<.45 else 0
                    if ready_samples>=48:
                        ready=True
                        break
        scan=[r for r in rows if r["phase"]=="scan"]
        fs=np.array([r["normal_n"] for r in scan])
        xs=[r["tcp"][0] for r in scan]
        metrics=dict(contact_confirmed_before_scan=ready,mean_force_n=float(fs.mean()),force_mae_n=float(np.abs(fs-3).mean()),
                     within_2_to_4_n=float(np.mean((fs>=2)&(fs<=4))),peak_force_n=max(r["normal_n"] for r in rows),
                     measured_scan_mm=float(1000*(xs[-1]-xs[0])),contact_fraction=float(np.mean(fs>.1)))
        passed=((ready or not gate) and metrics["within_2_to_4_n"]>=.90 and metrics["peak_force_n"]<=8 and metrics["measured_scan_mm"]>=75)
        move("retreat",tcp(),np.array([x1,0.,.20]),.6,.025)
    if args.record_scene:
        from replay_precision_pilots import save_replay
        save_replay(stage,args.out,scene_samples,list(meta.link_names),DT)
    return {"probe":args.probe if args.task!="rack" else None,"task":args.task,"case":case,"dt":DT,"physics":"Isaac Sim / CPU PhysX","steps":len(rows),"sim_s":len(rows)*DT,
            "passed":bool(passed),"metrics":metrics,"pick_yaw_deg":float(np.rad2deg(pick_yaw)) if sample is not None else None,
            "plate_tilt_deg":float(np.rad2deg(plate_angle)) if contact is not None else None}

try:
    result=run()
    import gzip
    with gzip.open(args.out/"trace.jsonl.gz","xt",encoding="utf8") as trace:
        for r in rows: trace.write(json.dumps(r,allow_nan=False)+"\n")
    (args.out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
    print("PILOT_RESULT",json.dumps(result),flush=True)
except BaseException:
    (args.out/"error.txt").write_text(traceback.format_exc(),"utf8")
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(1)
app.close()
