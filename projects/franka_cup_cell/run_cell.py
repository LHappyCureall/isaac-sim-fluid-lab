"""Isaac Sim standalone. Run a physical mug pick, 10 mL fill and tray placement."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def experiment(app, args, log):
    import carb
    import omni.usd
    import omni.physics.tensors as tensors
    from isaacsim.core.api import World
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.physx.bindings import _physx as pb
    from scipy.spatial.transform import Rotation
    from cup_scene import CellScene, DT, BENCH, PARK, FILL, TRAY, GATE_Z, ML, N, SCALE
    from panda_ik import ik, qhome, joint_names, vel
    from pxr import UsdPhysics

    view = World(stage_units_in_meters=1.,physics_dt=DT,rendering_dt=1/30,backend="numpy",device="cpu")
    physics = view.get_physics_context()
    physics.enable_gpu_dynamics(True)
    physics.set_broadphase_type("GPU")
    carb.settings.get_settings().set(pb.SETTING_UPDATE_TO_USD,True)
    carb.settings.get_settings().set("/physics/updateParticlesToUsd",True)
    stage = omni.usd.get_context().get_stage()
    rng = np.random.default_rng(args.seed)
    pick = np.array([.44,-.145]) + rng.uniform(-.004,.004,2)
    yaw = float(rng.uniform(-7.,7.))
    empty_mass = float(rng.uniform(.049,.059))
    scene = CellScene(stage)
    scene.furniture()
    base, fingers = scene.robot()
    scene.mug(pick,yaw,empty_mass)
    water = scene.dispenser(physics.prim_path)
    water_kg = float(UsdPhysics.MassAPI(water.GetPrim()).GetMassAttr().Get())
    if not np.isclose(water_kg, N*ML*.001):
        raise ValueError("Dispensed mass differs from the declared charge")
    if not args.headless:
        set_camera_view([1.05,-.84,.75],[.39,0.,.18])
    view.reset()
    sim = tensors.create_simulation_view("numpy",backend="physx",stage_id=omni.usd.get_context().get_stage_id())
    sim.set_subspace_roots("/")
    arm = sim.create_articulation_view(base)
    mug = sim.create_rigid_body_view("/World/Mug")
    hopper = sim.create_rigid_body_view("/World/Hopper")
    gate = sim.create_rigid_body_view("/World/Gate")
    touches = sim.create_rigid_contact_view("/World/Mug",fingers)
    assert arm.count==mug.count==hopper.count==gate.count==1 and touches.filter_count==2
    idx=np.array([0],np.uint32)
    order=[list(arm.shared_metatype.dof_names).index(n) for n in joint_names]
    commands=arm.get_dof_positions().copy()
    q=qhome.copy()
    tip=.100
    z_grip=BENCH+.031
    def xyz(xy,z):
        return np.array([*xy,z],dtype=float)
    target=xyz(pick,z_grip+.13)
    for _ in range(12):
        q=ik(q,target,0.,tip)
    commands[0,order]=q
    arm.set_dof_positions(commands,idx)
    arm.set_dof_velocities(np.zeros_like(commands),idx)
    arm.set_dof_position_targets(commands,idx)
    frame=0
    rows=[]
    gate_x=0.
    head_x=PARK[0]
    grip=.04
    def pose(x):
        return np.array([[x,PARK[1],GATE_Z,0.,0.,0.,1.]],dtype=np.float32)

    def observe(phase):
        transform=mug.get_transforms()[0].copy()
        rot=Rotation.from_quat(transform[3:])
        pts=np.asarray(water.GetPointsAttr().Get(),dtype=float)
        if pts.shape!=(N,3) or not np.isfinite(pts).all() or not np.isfinite(transform).all():
            raise ValueError("Missing particle or body state")
        local=rot.apply(pts-transform[:3],inverse=True)
        inside=(np.hypot(local[:,0],local[:,1])<.040*SCALE) & (local[:,2]>=.002*SCALE) & (local[:,2]<.0715*SCALE)
        forces=np.linalg.norm(touches.get_normal_contact_force_matrix(DT).reshape(2,3),axis=1)
        velocity=mug.get_velocities()[0]
        spilled=(~inside) & (pts[:,2] < BENCH+.008)
        # A particle on the tray/table lies outside the cup irrespective of the cup's later motion.
        row=dict(step=frame,phase=phase,cup=transform[:3].tolist(),in_cup=int(inside.sum()),
                 in_supply=int(((abs(pts[:,0]-head_x)<.012)&(abs(pts[:,1])<.012)&(pts[:,2]>GATE_Z)).sum()),
                 below_or_on_table=int(spilled.sum()),tilt_deg=float(np.degrees(np.arccos(np.clip(rot.as_matrix()[2,2],-1.,1.)))),
                 speed_m_s=float(np.linalg.norm(velocity[:3])),finger_normal_N=forces.tolist())
        rows.append(row)
        log.write(json.dumps(row,allow_nan=False)+"\n")
        return row

    def move(phase, end, seconds, jaw=None, head=None, slide=None):
        nonlocal frame,target,head_x,gate_x,grip,q
        start=target.copy()
        h0,g0,j0=head_x,gate_x,grip
        jaw=grip if jaw is None else jaw
        head=head_x if head is None else head
        slide=gate_x if slide is None else slide
        count=round(seconds/DT)
        for i in range(1,count+1):
            if not app.is_running():
                raise InterruptedError("Simulation window closed")
            t=i/count
            u=t*t*(3-2*t)
            if frame%3==0:
                ref=ik(q,start+(end-start)*u,0.,tip)
                ref[7:]=j0+(jaw-j0)*u
                dq=ref-q
                q+=np.clip(dq,-vel*(3*DT)*.80,vel*(3*DT)*.80)
                commands[0,order]=q
                arm.set_dof_position_targets(commands,idx)
            head_x=h0+(head-h0)*u
            gate_x=g0+(slide-g0)*u
            hopper.set_kinematic_targets(pose(head_x),idx)
            gate.set_kinematic_targets(pose(head_x+gate_x),idx)
            view.step(render=(not args.headless and frame%4==0))
            frame+=1
            if frame%6==0 or i==count:
                row=observe(phase)
        target=end.copy()
        grip=jaw
        return row

    open_jaw=.04
    jaw=args.jaw_mm/1000
    up=z_grip+.095
    clear=xyz(np.array([.35,-.145]),up+.035)
    grip_at=xyz(pick,z_grip)
    move("settle",target,.35)
    move("approach_empty",grip_at,1.)
    move("close_empty",grip_at,.45,jaw)
    move("lift_empty",xyz(pick,up),.85)
    move("carry_empty",xyz(FILL,up),1.25)
    move("lower_station",xyz(FILL,z_grip),.85)
    move("release_station",target,.35,open_jaw)
    move("leave_station",xyz(FILL,up),.75)
    station=move("park_arm",clear,.95)
    fill_ready=(station["in_cup"]==0 and station["in_supply"]==N and max(station["finger_normal_N"])<.02
                and np.linalg.norm(np.asarray(station["cup"][:2])-FILL)<.008
                and station["tilt_deg"]<6 and abs(station["cup"][2]-BENCH)<.004 and station["speed_m_s"]<.02)
    final=station
    dose=None
    if fill_ready:
        move("dock_dispenser",clear,1.10,head=FILL[0])
        move("uncap",clear,.4,slide=.048)
        move("drain",clear,.85)
        move("cap",clear,.35,slide=0.)
        dose=move("undock_dispenser",clear,1.05,head=PARK[0])
        # Re-observe the physical cup for the second grasp.
        at=np.asarray(dose["cup"][:2])
        move("return_hand",xyz(at,up),1.0)
        move("approach_full",xyz(at,z_grip),.8)
        move("close_full",target,.45,jaw)
        move("lift_full",xyz(at,up),1.05)
        move("carry_full",xyz(TRAY,up),1.65)
        move("lower_tray",xyz(TRAY,z_grip+.004),1.0)
        move("release_tray",target,.4,open_jaw)
        move("retreat",xyz(TRAY,up),.8)
        final=move("settle_tray",target,.6)

    def carry(phase):
        subset=[r for r in rows if r["phase"]==phase]
        return {"min_lift_mm":1000*min((r["cup"][2]-BENCH for r in subset),default=0.),
                "mean_normal_per_finger_N":float(np.mean([r["finger_normal_N"] for r in subset])) if subset else None,
                "bilateral_fraction":sum(min(r["finger_normal_N"])>.02 for r in subset)/max(len(subset),1)}
    empty,full=carry("carry_empty"),carry("carry_full")
    tray_mm=float(1000*np.linalg.norm(np.asarray(final["cup"][:2])-TRAY))
    final_ml=final["in_cup"]*ML
    settled=[r for r in rows if r["phase"]=="settle_tray"]
    tray_stable=bool(settled and all(r["speed_m_s"]<=.015 and max(r["finger_normal_N"])<.02
                         and abs(r["cup"][2]-BENCH-.004)<=.004 and r["tilt_deg"]<=5 for r in settled))
    gates=dict(empty_pick=empty["min_lift_mm"]>=50 and empty["bilateral_fraction"]>=.8,
               station_release=bool(fill_ready),fill=bool(dose and dose["in_cup"]*ML>=9.5),
               full_pick=full["min_lift_mm"]>=50 and full["bilateral_fraction"]>=.8,
               tray=bool(fill_ready and tray_mm<=8 and tray_stable),
               retained=N-final["in_cup"]<=1 and max(r["below_or_on_table"] for r in rows)<=1)
    return dict(seed=args.seed,command_per_finger_mm=args.jaw_mm,empty_mass_g=1000*empty_mass,
                initial_xy_m=pick.tolist(),yaw_deg=yaw,step_s=DT,physical_s=round(frame*DT,3),
                empty_carry=empty,full_carry=full,station_xy_error_mm=float(1000*np.linalg.norm(np.asarray(station["cup"][:2])-FILL)),
                station_ml=None if dose is None else dose["in_cup"]*ML,final_ml=final_ml,tray_xy_error_mm=tray_mm,
                final_tilt_deg=final["tilt_deg"],max_sampled_spill_particles=max(r["below_or_on_table"] for r in rows),
                particles=N,particle_ml=ML,water_mass_kg=water_kg,final_outside_particles=N-final["in_cup"],
                gates=gates,passed=all(gates.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=0)
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--jaw-mm",type=float)
    options.add_argument("--policy",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--headless",action="store_true")
    args=parser.parse_args()
    if args.policy:
        model=json.loads(args.policy.read_text(encoding="utf8"))
        if model["kind"]!="cup_cell_contact_grip_v1":
            parser.error("Unsupported grip policy")
        args.jaw_mm=model["jaw_mm"]
    if args.jaw_mm is None:
        args.jaw_mm=26.
    if not 1 <= args.jaw_mm <= 39:
        parser.error("jaw-mm must be between 1 and 39 per finger")
    root=Path(os.environ["ISAAC_PATH"])
    if args.out is None:
        from datetime import datetime
        args.out=root/"droplet_out/franka_cup_cell"/datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")
    args.out.mkdir(parents=True,exist_ok=False)
    ik_dir=Path(__file__).resolve().parents[1]/"franka_air_hockey"
    if not (ik_dir/"panda_ik.py").is_file():
        ik_dir=root/"projects/franka_air_hockey"
    sys.path.insert(0,str(ik_dir))
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":args.headless,"width":960,"height":640,"renderer":"RayTracedLighting",
                       "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                                     "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    code=0
    try:
        start=time.monotonic()
        with (args.out/"trace.jsonl").open("x",encoding="utf8",buffering=1) as log:
            result=experiment(app,args,log)
        result["wall_s"]=round(time.monotonic()-start,2)
        result["source_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                (Path(__file__),Path(__file__).with_name("cup_scene.py"),ik_dir/"panda_ik.py")}
        (args.out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
        print("CUP_CELL_RESULT",json.dumps(result),flush=True)
        if not args.headless:
            while app.is_running():
                app.update()
    except Exception:
        import traceback
        traceback.print_exc()
        code=1
    finally:
        app.close(exit_code=code)
