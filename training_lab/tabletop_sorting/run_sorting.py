"""UMI-inspired limited-range dynamic sorting with RGB and physical flight evidence."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sort_vision import BINS,CATALOG,fit,infer,layout,observe

HERE=Path(__file__).resolve().parent
OFFSETS=(.008,.032,.055)
DT=1/120
RIM=.161


def save(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(name,xyz,kind):
    x,y,z=xyz
    dx,dy=np.asarray([x,y])-BINS[kind]
    footprint=np.hypot(dx,dy)<.093 if kind=="round" else abs(dx)<.097 and abs(dy)<.089
    return bool(footprint and .106 < z < RIM+.004)


def evidence(name,kind,tr,start,opening, *, size_mm=None):
    # Columns: physics tick, xyz, linear velocity xyz, finger contact forces L/R.
    contact=tr[:,7:].max(1)>.015
    both=tr[:,7:].min(1)>.025
    lifted=bool(np.count_nonzero(both[:opening] & (tr[:opening,3]>.21))>=6)
    during=np.flatnonzero(contact[start:opening+18])+start
    released=None if not len(during) else int(during[-1]+1)
    flight=0.; air_frames=0; vy=None; outside=False
    if released is not None:
        zmargin=max(CATALOG[name][1:4] if size_mm is None else size_mm)/2000
        j=released
        while j<len(tr) and not contact[j] and tr[j,3]>RIM+zmargin+.002:
            j+=1
        air_frames=j-released
        if air_frames:
            flight=float(tr[j-1,2]-tr[released,2])
            vy=float(tr[released,5])
            outside=bool(tr[released,2]<BINS[kind][1]-(.095 if kind=="round" else .092))
    dynamic=bool(lifted and outside and released is not None and released>=opening and air_frames>=4 and flight>=.025 and vy is not None and vy>.12)
    settled=all(inside(name,r[1:4],kind) and np.linalg.norm(r[4:7])<.035 and max(r[7:])<.015 for r in tr[-36:])
    return dict(lifted=lifted,air_frames=air_frames,free_forward_mm=round(1000*flight,2),
                release_forward_m_s=vy,release_outside_front_rim=outside,dynamic=dynamic,settled=settled,
                final_xyz=tr[-1,1:4].tolist(),last_sample_speed_m_s=float(np.linalg.norm(tr[-1,4:7])))


def summarize(rows):
    return dict(scenes=len(rows),scene_pass=sum(r["passed"] for r in rows),objects=6*len(rows),
                detected=sum(c.get("detected",False) for r in rows for c in r["items"]),
                classified=sum(c.get("classified",False) for r in rows for c in r["items"]),
                lifted=sum(c.get("lifted",False) for r in rows for c in r["items"]),
                dynamic=sum(c.get("dynamic",False) for r in rows for c in r["items"]),
                outside_release=sum(c.get("release_outside_front_rim",False) for r in rows for c in r["items"]),
                correct_bin_and_stable=sum(c.get("final_correct_bin",False) for r in rows for c in r["items"]),
                passed=sum(c["passed"] for r in rows for c in r["items"]),
                mean_physics_s=round(np.mean([r["physics_s"] for r in rows]),2),
                mean_wall_s=round(np.mean([r["wall_s"] for r in rows]),2))


def images(rig,seed,half):
    items=layout(seed,half); rig.reset(items)
    rgb=rig.cam.capture()
    return items,rgb,observe(rgb)


def collect(rig,pairs):
    data=[]; missing=0
    for seed in pairs:
        for half in (0,1):
            items,_,obs=images(rig,seed,half)
            for item,v in zip(items,obs):
                if v is None:
                    missing+=1
                    continue
                n=item["name"]
                data.append(dict(**v,seed=seed,half=half,name=n,bin=CATALOG[n][0],xy=rig.pos(n)[:2].tolist()))
    return data,missing


def physical(rig,seed,half,model,split,out,delay=0,compensate=False):
    wall=time.monotonic(); items,rgb,views=images(rig,seed,half)
    if not (out/"initial_rgb.png").exists():
        from PIL import Image
        Image.fromarray(rgb).save(out/"initial_rgb.png")
    if rig.preview is not None:
        rig.save_preview(out/"table_before.png")
    records=[]; lanes=Counter()
    for idx,(item,v) in enumerate(zip(items,views)):
        name=item["name"]; truth=CATALOG[name][0]
        r=dict(name=name,slot=idx,truth=truth,color=item["color"],mass_g=item["mass_g"],
               detected=v is not None,passed=False)
        if v is not None:
            kind,xy=infer(v,model["vision"])
            lane=(0.,-.032,.032,-.015,.015,0.)[lanes[kind]%6]; lanes[kind]+=1
            release=model["release_y"][kind]-(.66*delay*DT if compensate else 0.)
            tr,start,opening,applied=rig.toss(name,xy,kind,release,lane,delay,
                out/"table_in_flight.png" if rig.preview is not None and idx==0 else None)
            np.savez_compressed(out/f"{split}_{seed}_{half}_{idx}.npz",frames=tr,start=start,open_command=opening,open_applied=applied)
            r.update(aim=kind,classified=kind==truth,command_xy=xy.tolist(),open_delay_ticks=applied-opening,**evidence(name,kind,tr,start,applied))
        records.append(r)
    # Read every body again after the sixth throw; a later impact may eject it.
    window=[]
    for _ in range(4):
        rig.move(.10,rig.park,.04)
        window.append({r["name"]:rig.read_motion(r["name"]) for r in records})
    for r in records:
        n=r["name"]
        final=all(inside(n,f[n][1:4],r["truth"]) and np.linalg.norm(f[n][4:7])<.035 for f in window)
        r["final_correct_bin"]=bool(final)
        r["passed"]=bool(r.get("classified") and r.get("dynamic") and r.get("settled") and final)
    if rig.preview is not None:
        rig.save_preview(out/"table_sorted.png")
    row=dict(split=split,scene_seed=seed,half=half,items=records,physics_s=rig.tick*DT,wall_s=time.monotonic()-wall,
             passed=all(r["passed"] for r in records))
    with (out/"scenes.jsonl").open("a",encoding="utf8") as f: f.write(json.dumps(row,allow_nan=False)+"\n")
    print(split,seed,half,"passed",sum(r["passed"] for r in records),"/6",[(r["name"],r.get("aim"),r.get("lifted"),r.get("free_forward_mm"),r["final_correct_bin"]) for r in records],flush=True)
    return row


def run(args,rig,out):
    base=args.seed
    if args.mode=="demo":
        model=json.loads(args.model.read_text(encoding="utf8"))
        r=physical(rig,base,0,model,"demo",out)
        if not args.headless:
            while rig.app.is_running(): rig.app.update()
        return {"demo":summarize([r])}
    pilot=args.mode=="pilot"
    offsets=(.032,) if pilot else OFFSETS
    train_seeds=list(range(base,base+(3 if pilot else 12)))
    val_seeds=list(range(base+100,base+100+(1 if pilot else 3)))
    save(out/"protocol.json",dict(start_utc=datetime.now(timezone.utc).isoformat(),catalog=CATALOG,offsets=offsets,
         vision_train=train_seeds,vision_validation=val_seeds,physical_calibration=base+200,
         latency_pair_seed=base+500,latency_ticks=6,validation=base+300,test_seeds=[] if pilot else list(range(base+400,base+403)),
         sources={f:sha(HERE/f) for f in ("sort_scene.py","sort_vision.py","run_sorting.py")},
         success="correct RGB class, bilateral lift, release after opening outside front rim, 4 free frames above rim at >0.12 m/s initial forward speed with >=25mm forward travel, 0.3s settled in bin and final group recheck"))
    train,miss=collect(rig,train_seeds); val,missing_val=collect(rig,val_seeds)
    vision=fit(train); save(out/"rgb_training.json",train)
    correct=sum(infer(v,vision)[0]==v["bin"] for v in val)
    pixerr=[float(np.linalg.norm(infer(v,vision)[1]-v["xy"])*1000) for v in val]
    camera=dict(samples=len(train),missed_train=miss,validation_total=len(val)+missing_val,validation_correct=correct,
                validation_missing=missing_val,mean_localization_mm=float(np.mean(pixerr)),worst_localization_mm=max(pixerr))
    print("RGB",camera,flush=True)
    scores={}
    for i,y in enumerate(offsets):
        model=dict(vision=vision,release_y={k:y for k in BINS})
        rows=[physical(rig,base+200,h,model,f"cal{i}",out) for h in (0,1)]
        scores[y]={}
        for k in BINS:
            group=[r for row in rows for r in row["items"] if r["truth"]==k]
            passed=sum(r["passed"] for r in group)
            # Only successful physical trials break ties by landing distance to bin centre.
            errors=[np.linalg.norm(np.array(r["final_xyz"][:2])-BINS[k]) for r in group if r["passed"]]
            scores[y][k]=(passed,round(float(np.mean(errors)),5) if errors else 10.)
    best={k:min(offsets,key=lambda y:(-scores[y][k][0],scores[y][k][1],abs(y-.032))) for k in BINS}
    model=dict(version="rgb_shape_toss_v1",vision=vision,release_y=best)
    save(out/"model.json",model)
    frozen=sha(out/"model.json")
    save(out/"freeze.json",dict(model_sha=frozen,utc=datetime.now(timezone.utc).isoformat()))
    print("FROZEN",best,flush=True)
    if pilot: return dict(camera=camera,calibration=scores)
    validate=[physical(rig,base+300,h,model,"validation",out) for h in (0,1)]
    test=[physical(rig,s,h,model,"test",out) for s in range(base+400,base+403) for h in (0,1)]
    latency={}
    for role,compensate in (("delayed",False),("compensated",True)):
        cases=[physical(rig,base+500,h,model,role,out,delay=6,compensate=compensate) for h in (0,1)]
        latency[role]=summarize(cases)
    if sha(out/"model.json")!=frozen: raise ValueError("Frozen weights changed during evaluation")
    return dict(camera=camera,calibration=scores,latency=latency,release_y=best,model_sha=sha(out/"model.json"),
                validation=summarize(validate),test=summarize(test),
                by_type={n:sum(r["passed"] for row in test for r in row["items"] if r["name"]==n) for n in CATALOG})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("pilot","train","demo"),default="train")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--seed",type=int)
    p.add_argument("--preview",action="store_true",help="Save an actual overview and flight frame in demo mode")
    p.add_argument("--model",type=Path,default=HERE/"sorting_model.json")
    a=p.parse_args()
    if a.seed is None:
        from secrets import randbelow
        a.seed=randbelow(1_000_000_000)
    sdk=Path(os.environ["ISAAC_PATH"]); root=HERE.parents[1]
    for path in (root/"projects/franka_cup_cell",root/"projects/franka_air_hockey",root/"training_lab/cup_handling/vision_training"):
        sys.path.append(str(path))
    out=sdk/"training_lab/runs/tabletop_sorting"/(a.mode+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    gui=a.mode=="demo" and not a.headless
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":not gui,"renderer":"RayTracedLighting","width":1100,"height":750,
        "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false","--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    status=1
    try:
        from sort_scene import Rig
        rig=Rig(app,gui)
        if a.mode=="demo" and a.preview: rig.make_preview()
        summary=run(a,rig,out)
        save(out/"summary.json",summary);print("COMPLETE",out,summary,flush=True);status=0
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


if __name__=="__main__":
    main()
