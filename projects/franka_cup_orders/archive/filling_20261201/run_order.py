"""Standalone Isaac Sim. Receive an order, pick each mug, dose it and place it in its slot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
import numpy as np

HERE=Path(__file__).resolve().parent

def utc():
    return datetime.now(timezone.utc).isoformat()

def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")

def run(app,args,leads,jaw_mm):
    import carb
    import omni.usd
    import omni.physics.tensors as tensors
    from isaacsim.core.api import World
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.physx.bindings import _physx as pb
    from scipy.spatial.transform import Rotation
    from pxr import UsdPhysics
    from order_scene import OrderScene, N, IDS, GOALS, PADS, SLOTS, scan_pads, GATE_Z
    from cup_scene import BENCH, DT, FILL, PARK, ML, SCALE
    from panda_ik import ik,qhome,joint_names,vel

    view=World(stage_units_in_meters=1.,physics_dt=DT,rendering_dt=1/30,backend="numpy",device="cpu")
    physics=view.get_physics_context()
    physics.enable_gpu_dynamics(True)
    physics.set_broadphase_type("GPU")
    carb.settings.get_settings().set(pb.SETTING_UPDATE_TO_USD,True)
    carb.settings.get_settings().set("/physics/updateParticlesToUsd",True)
    ctx=omni.usd.get_context()
    stage=ctx.get_stage()
    scene=OrderScene(stage)
    rng=np.random.default_rng(args.seed)
    if args.calibrate:
        scene.furniture()
        scene.mug(FILL,0.,.055)
        paths={"fixture":"/World/Mug"}
    else:
        scene.add_cups(args.layout,rng)
        base,fingers=scene.robot()
        paths={n:"/World/Cup"+n for n in IDS}
    water=scene.reservoir(physics.prim_path)
    mass=float(UsdPhysics.MassAPI(water.GetPrim()).GetMassAttr().Get())
    if not np.isclose(mass,N*ML*.001):
        raise ValueError("Unexpected inventory mass")
    if not args.headless:
        set_camera_view([.96,-.76,.72],[.45,.0,.15])
    view.reset()
    sim=tensors.create_simulation_view("numpy",backend="physx",stage_id=ctx.get_stage_id())
    sim.set_subspace_roots("/")
    cups={n:sim.create_rigid_body_view(path) for n,path in paths.items()}
    hopper=sim.create_rigid_body_view("/World/Hopper")
    gate=sim.create_rigid_body_view("/World/Gate")
    left_gate=sim.create_rigid_body_view("/World/LeftGate")
    idx=np.array([0],np.uint32)
    high=BENCH+.031+.095
    low=BENCH+.031
    target=np.array([.35,-.01,high+.12])
    clear=np.array([.32,-.015,high+.065])
    head=float(PARK[0])
    slide=0.
    jaw=.04
    frame=0
    peak=0
    records=[]
    tests={}
    actual_stock_at_close={}
    observed_layout=None
    color_counts=None
    if not args.calibrate:
        arm=sim.create_articulation_view(base)
        contacts={n:sim.create_rigid_contact_view(path,fingers) for n,path in paths.items()}
        dofs=[list(arm.shared_metatype.dof_names).index(n) for n in joint_names]
        q=qhome.copy()
        for _ in range(12):
            q=ik(q,target,0.,.100)
        commands=arm.get_dof_positions().copy()
        commands[0,dofs]=q
        arm.set_dof_positions(commands,idx)
        arm.set_dof_velocities(np.zeros_like(commands),idx)
        arm.set_dof_position_targets(commands,idx)
    def points():
        p=np.asarray(water.GetPointsAttr().Get(),dtype=float)
        if p.shape!=(N,3) or not np.isfinite(p).all():
            raise ValueError("Invalid fluid frame")
        return p
    def stock(p):
        return int(((np.abs(p[:,0]-head)<.020)&(np.abs(p[:,1])<.017)&(p[:,2]>GATE_Z)).sum())
    def inspect():
        nonlocal peak
        p=points()
        used=np.zeros(N,dtype=bool)
        states={}
        for n,body in cups.items():
            t=body.get_transforms()[0]
            rot=Rotation.from_quat(t[3:])
            local=rot.apply(p-t[:3],inverse=True)
            inside=(np.hypot(local[:,0],local[:,1])<.040*SCALE)&(local[:,2]>=.002*SCALE)&(local[:,2]<.0715*SCALE)
            if np.any(inside & used):
                raise ValueError("Overlapping cups")
            used|=inside
            forces=[] if args.calibrate else np.linalg.norm(contacts[n].get_normal_contact_force_matrix(DT).reshape(2,3),axis=1).tolist()
            states[n]=dict(p=t[:3].tolist(),tilt=float(np.degrees(np.arccos(np.clip(rot.as_matrix()[2,2],-1.,1.)))),
                speed=float(np.linalg.norm(body.get_velocities()[0,:3])),count=int(inside.sum()),force=forces)
        spill=int(((~used)&(p[:,2]<BENCH+.009)).sum())
        peak=max(peak,spill)
        return dict(frame=frame,stock=stock(p),spill=spill,cups=states)
    def pose(x):
        return np.array([[x,0.,GATE_Z,0.,0.,0.,1.]],np.float32)
    def move(phase,seconds,end=None,grip=None,head_to=None,slide_to=None,until=None):
        nonlocal target,jaw,head,slide,frame
        start=target.copy()
        end=start if end is None else np.asarray(end,float)
        j0,h0,s0=jaw,head,slide
        j1=jaw if grip is None else grip
        h1=head if head_to is None else head_to
        s1=slide if slide_to is None else slide_to
        ni=max(1,round(seconds/DT))
        block=[]
        for i in range(1,ni+1):
            if not app.is_running():
                raise InterruptedError("Simulation closed")
            t=i/ni
            u=t*t*(3-2*t)
            if not args.calibrate and frame%3==0:
                ref=ik(q,start+(end-start)*u,0.,.100)
                ref[7:]=j0+(j1-j0)*u
                q[:]+=np.clip(ref-q,-vel*3*DT*.80,vel*3*DT*.80)
                commands[0,dofs]=q
                arm.set_dof_position_targets(commands,idx)
            head=h0+(h1-h0)*u
            slide=s0+(s1-s0)*u
            hopper.set_kinematic_targets(pose(head),idx)
            gate.set_kinematic_targets(pose(head+slide),idx)
            left_gate.set_kinematic_targets(pose(head-slide),idx)
            view.step(render=False)
            if not args.headless and frame%4==0:
                view.render()
            frame+=1
            if frame%6==0 or i==ni:
                row=inspect()
                block.append(row)
            if until is not None and until(stock(points())):
                break
        target=end.copy()
        jaw=j1
        last=inspect()
        if not block or block[-1]["frame"]!=frame:
            block.append(last)
        records.append(dict(phase=phase,rows=block))
        return block
    def fill(n):
        cup="fixture" if args.calibrate else n
        move("dock",1.10,head_to=FILL[0])
        before=inspect()
        initial=before["stock"]
        limit=GOALS[n]-leads[n]
        reached=lambda count:(initial-count)*ML>=limit
        # Open gradually. At low head a wider opening breaks the residual bridge.
        for width in (.0038,.006,.010,.016):
            if reached(stock(points())):
                break
            move("open",.36,slide_to=width,until=reached)
            if not reached(stock(points())):
                move("meter",.35,until=reached)
        released=(initial-stock(points()))*ML
        move("close",.025,slide_to=0.)
        move("settle_stream",.65)
        coarse=(inspect()["cups"][cup]["count"]-before["cups"][cup]["count"])*ML
        corrections=[]
        for _ in range(5):
            snap=inspect()
            received=(snap["cups"][cup]["count"]-before["cups"][cup]["count"])*ML
            deficit=GOALS[n]-received
            if deficit<=.29:
                break
            start_stock=snap["stock"]
            dose=min(.65,max(.08,deficit-.24))
            trim=lambda count:(start_stock-count)*ML>=dose
            for width in (.0021,.0028,.0036,.005,.008,.013):
                if trim(stock(points())):
                    break
                move("trim_open",.24,slide_to=width,until=trim)
                if not trim(stock(points())):
                    move("trim_flow",.075,until=trim)
            move("trim_close",2*DT,slide_to=0.)
            move("trim_settle",.45)
            corrections.append((inspect()["cups"][cup]["count"]-before["cups"][cup]["count"])*ML)
        move("rest_before_undock",.5)
        move("undock",1.05,head_to=PARK[0])
        after=inspect()
        delivered=(after["cups"][cup]["count"]-before["cups"][cup]["count"])*ML
        actual_stock_at_close[n]=dict(goal_ml=GOALS[n],lead_ml=leads[n],release_trigger_ml=released,
            coarse_ml=coarse,corrections_ml=corrections,actual_ml=delivered,delta_ml=delivered-GOALS[n],
            initial_source_particles=initial,after_stock=after["stock"])
        print("DOSE",n,actual_stock_at_close[n],flush=True)
    def xyz(p,z):
        return [*p,z]
    def carry_ok(block,n):
        cs=[r["cups"][n] for r in block]
        return min(s["p"][2]-BENCH for s in cs)>=.050 and sum(min(s["force"])>.02 for s in cs)/len(cs)>=.80
    move("initial_settle",.35)
    if not args.calibrate:
        observed_layout,color_counts=scan_pads(stage,view,args.out)
        print("RGB",observed_layout,color_counts,flush=True)
    if args.calibrate or sorted(observed_layout)==list(IDS):
        for n in args.sequence:
            if args.calibrate:
                fill(n)
                continue
            p=PADS[observed_layout.index(n)]
            tray=SLOTS[n]
            move("over_pick",1.15,xyz(p,high))
            move("approach_empty",1.,xyz(p,low))
            move("close_empty",.45,grip=jaw_mm/1000.)
            move("lift_empty",.85,xyz(p,high))
            empty=move("carry_empty",1.25,xyz(FILL,high))
            move("lower_station",.85,xyz(FILL,low))
            move("release_station",.35,grip=.04)
            move("leave_station",.75,xyz(FILL,high))
            stat=move("park_arm",.95,clear)[-1]["cups"][n]
            ready=(np.linalg.norm(np.array(stat["p"][:2])-FILL)<.008 and stat["count"]==0 and
                   max(stat["force"])<.02 and stat["speed"]<.02 and stat["tilt"]<6 and abs(stat["p"][2]-BENCH)<.004)
            tests[n]={"empty_carry":bool(carry_ok(empty,n)),"station":bool(ready)}
            print("PICK",n,tests[n],stat["p"],flush=True)
            if not ready:
                break
            fill(n)
            at=inspect()["cups"][n]["p"][:2]
            move("return_hand",1.,xyz(at,high))
            move("approach_full",.80,xyz(at,low))
            move("close_full",.45,grip=jaw_mm/1000.)
            move("lift_full",1.05,xyz(at,high))
            full=move("carry_full",1.65,xyz(tray,high))
            move("lower_tray",1.,xyz(tray,low+.004))
            move("release_tray",.4,grip=.04)
            move("retreat",.8,xyz(tray,high))
            settle=move("settle_tray",.60)
            tests[n].update(full_carry=bool(carry_ok(full,n)),stable=all(r["cups"][n]["speed"]<.015 and
                max(r["cups"][n]["force"])<.02 for r in settle))
    final=inspect()
    remaining=final["stock"]
    delivered=sum(s["count"] for s in final["cups"].values())
    outside=N-remaining-delivered
    for n,g in tests.items():
        s=final["cups"][n]
        g.update(correct_dose=abs(s["count"]*ML-GOALS[n])<=.5,
            correct_slot=bool(np.linalg.norm(np.array(s["p"][:2])-SLOTS[n])<=.008 and abs(s["p"][2]-BENCH-.004)<.004 and s["tilt"]<=5 and s["speed"]<.015))
    done=(not args.calibrate and observed_layout==args.layout and len(tests)==3 and
          all(all(tests[n].get(k,False) for k in ("station","empty_carry","full_carry","stable","correct_dose","correct_slot")) for n in IDS)
          and 0<=outside<=1 and peak<=1)
    with (args.out/"trace.jsonl").open("x",encoding="utf8") as f:
        for record in records:
            f.write(json.dumps(record,allow_nan=False)+"\n")
    return dict(kind="station_calibration" if args.calibrate else "three_cup_order",seed=args.seed,sequence=args.sequence,
        layout=None if args.calibrate else args.layout,camera_layout=observed_layout,rgb_counts=color_counts,
        total_particles=N,particle_ml=ML,source_mass_kg=mass,remaining=remaining,outside_particles=outside,
        peak_sampled_table_spill_particles=peak,final_ml={n:s["count"]*ML for n,s in final["cups"].items()},
        doses=actual_stock_at_close,gates=tests,physics_s=round(frame*DT,3),passed=done)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=12121)
    p.add_argument("--layout",default="BCA")
    p.add_argument("--sequence",default="ABC")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--policy",type=Path)
    p.add_argument("--initial-lead",type=float,default=.25)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if any(sorted(s)!=list("ABC") for s in (args.layout,args.sequence)):
        p.error("Sequence and layout must each be a permutation of ABC")
    root=Path(os.environ["ISAAC_PATH"])
    for name in ("franka_air_hockey","franka_cup_cell"):
        d=HERE.parent/name
        if not d.is_dir():
            d=root/"projects"/name
        sys.path.insert(0,str(d))
        if name=="franka_cup_cell":
            jaw=json.loads((d/"policy.json").read_text())["jaw_mm"]
    model=args.policy or HERE/"order_policy.json"
    if args.calibrate and args.policy is None:
        leads=dict.fromkeys("ABC",args.initial_lead)
        model_hash=None
    else:
        raw=model.read_bytes()
        policy=json.loads(raw)
        if policy["kind"]!="three_cup_metering_v1":
            raise ValueError("Unexpected metering policy")
        leads=policy["lead_ml"]
        model_hash=hashlib.sha256(raw).hexdigest()
    if set(leads)!=set("ABC") or not all(np.isfinite(v) and 0<=v<=4 for v in leads.values()):
        raise ValueError("Invalid closing leads")
    args.out=args.out or root/"droplet_out/franka_cup_orders"/datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")
    args.out.mkdir(exist_ok=False,parents=True)
    dump(args.out/"start.json",dict(utc=utc(),model_sha256=model_hash,seed=args.seed,sequence=args.sequence,layout=args.layout,
        source_sha256={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ("run_order.py","order_scene.py")}))
    from isaacsim import SimulationApp
    t=time.monotonic()
    app=SimulationApp({"headless":args.headless,"width":960,"height":640,"renderer":"RayTracedLighting",
        "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false","--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    code=0
    try:
        result=run(app,args,leads,jaw)
        result.update(wall_s_including_startup=round(time.monotonic()-t,2),completed_utc=utc(),model_sha256=model_hash)
        dump(args.out/"result.json",result)
        print("ORDER_RESULT",result,flush=True)
        if not args.headless:
            while app.is_running():
                app.update()
    except Exception:
        import traceback
        traceback.print_exc()
        code=1
    finally:
        app.close(exit_code=code)

if __name__=="__main__":
    main()
