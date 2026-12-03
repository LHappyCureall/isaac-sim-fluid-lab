"""Train and evaluate a Franka RGB-D sorter on freely placed and stacked objects."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
from secrets import randbelow
import sys
import traceback

HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args,rig,out,base_dir):
    import numpy as np
    from clutter_stock import STOCK,layout
    from clutter_trials import order,play,referee
    from clutter_vision import fit,infer,observe
    from run_sorting import save
    seed=args.seed
    if args.mode=="demo":
        model=json.loads(args.model.read_text(encoding="utf8"))
        print("DEMO",args.count,"pieces; model",args.model,flush=True)
        return play(rig,args.count,seed,model,"demo",out,item=args.item)
    pilot=args.mode=="pilot"
    isolated=[]
    for repeat in range(1 if pilot else 5):
        shuffled=np.random.default_rng(seed+repeat).permutation(list(STOCK)).tolist()
        for part in range(3):
            s=seed+10+3*repeat+part
            isolated.append((s,layout(shuffled[12*part:12*part+12],s,False)))
    def scenes(offset,num):
        return [(s,order(n,s)) for i in range(num) for n in (16,36) for s in [seed+offset+i*2+(n==36)]]
    train=isolated+scenes(40,1 if pilot else 4)
    validation=scenes(100,1 if pilot else 3)
    tests=[] if pilot else [(n,seed+300+i*2+(n==36)) for i in range(2) for n in (16,36)]
    save(out/"protocol.json",dict(seed=seed,mode=args.mode,stock=STOCK,train_seeds=[s for s,_ in train],
         vision_validation=[s for s,_ in validation],order_calibration=[[n,seed+200+(n==36)] for n in (16,36)],
         test=tests,utc=datetime.now(timezone.utc).isoformat(),k=[1,3,5],ranking=["clearance","top_first"],
         physical_selection="maximize strict objects across paired calibration tables, then fewer neighbor displacements above 10mm",
         max_attempts="ceil(1.35 * objects)",simulator_sources={n:digest(p) for n,p in
         {**{n:HERE/n for n in ("clutter_stock.py","clutter_vision.py","clutter_scene.py","clutter_trials.py","run_clutter_sorting.py","sort_scene.py","run_sorting.py")},
          "sort_vision.py":base_dir/"sort_vision.py","original_release_model":base_dir/"sorting_model.json"}.items()}))
    def capture(orders):
        data=[]
        totals=[]
        for s,items in orders:
            rig.reset(items)
            rgb,depth=rig.image()
            views=observe(rgb,depth)
            matches=referee(rig,views,list(items))
            for i,n,err in matches:
                data.append(dict(name=n,shape=views[i]["shape"],layout=s,xy_error_mm=1000*err))
            totals.append(dict(seed=s,total=len(items),detections=len(views),matched=len(matches)))
        return data,totals
    training,tcounts=capture(train)
    val,vcounts=capture(validation)
    if not training or not val:
        raise RuntimeError(f"Empty RGB-D training or validation. {tcounts} {vcounts}")
    save(out/"camera_samples.json",dict(train=training,validation=val,train_coverage=tcounts,validation_coverage=vcounts))
    choices={}
    for k in (3,1,5):
        rgb_model=fit(training,k)
        hits=sum(infer(r,rgb_model)[0]==STOCK[r["name"]][0] for r in val)
        choices[k]=hits
    best=max(choices,key=choices.get)
    model=dict(version="clutter_rgbd_v1",vision=fit(training,best),release_y=json.loads((base_dir/"sorting_model.json").read_text())["release_y"],order="clearance")
    camera=dict(samples=len(training),variants=len({r["name"] for r in training}),val_matched=len(val),
                val_total=sum(r["total"] for r in vcounts),val_correct=choices[best],selected_k=best,correct_by_k=choices)
    print("CAMERA",camera,flush=True)
    calibration={}
    for policy in (["clearance"] if pilot else ["clearance","top_first"]):
        model["order"]=policy
        rows=[play(rig,n,seed+200+(n==36),model,policy,out,limit=2 if pilot else None) for n in (16,36)]
        calibration[policy]=[sum(r["strict"] for r in rows),sum(r["neighbour_events"] for r in rows)]
    model["order"]=max(calibration,key=lambda k:(calibration[k][0],-calibration[k][1]))
    save(out/"model.json",model)
    frozen=digest(out/"model.json")
    save(out/"freeze.json",dict(utc=datetime.now(timezone.utc).isoformat(),sha256=frozen))
    rows=[play(rig,n,s,model,"test",out) for n,s in tests]
    if digest(out/"model.json")!=frozen:
        raise RuntimeError("Model changed after calibration")
    keys=("seed","count","strict","correct","wrong","attempts","neighbour_events","initial_seen","ever_seen","elevated_after_settle","physics_s","wall_s")
    return dict(camera=camera,model_sha=frozen,order=model["order"],calibration=calibration,
                tests=[{k:r[k] for k in keys} for r in rows])


def main():
    from clutter_counts import TRAY_CAPACITY,add_table_options,table_bounds,deployment_path,draw_count
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("train","pilot","demo"),default="train")
    add_table_options(p)
    p.add_argument("--headless",action="store_true")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--out",type=Path)
    p.add_argument("--model",type=Path)
    a=p.parse_args()
    bounds=table_bounds(p,a)
    if a.mode!="demo" and bounds is not None:
        p.error("Use train_clutter_next.bat for custom training counts; this benchmark uses 16 and 36.")
    if a.seed is None:
        a.seed=randbelow(1_000_000_000)
    sdk=Path(os.environ["ISAAC_PATH"])
    if a.mode=="demo":
        import numpy as np
        if a.seed<0:
            p.error("Seed must be non-negative")
        a.count=16 if bounds is None else draw_count(np.random.default_rng(a.seed),*bounds)
        if a.model is None:
            default=HERE/"clutter_model.json"
            scoped=deployment_path(sdk/"training_lab/runs/tabletop_sorting",default,bounds,a.item)
            a.model=scoped if scoped.is_file() else default
    root=next((path for path in HERE.parents if (path/"training_lab/tabletop_sorting/sort_vision.py").is_file()),sdk)
    base=root/"training_lab/tabletop_sorting"
    for path in (base,root/"projects/franka_cup_cell",root/"projects/franka_air_hockey",root/"training_lab/cup_handling/vision_training"):
        sys.path.append(str(path))
    out=a.out or sdk/"training_lab/runs/tabletop_sorting"/("clutter_"+a.mode+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    from isaacsim import SimulationApp
    gui=a.mode=="demo" and not a.headless
    app=SimulationApp({"headless":not gui,"renderer":"RayTracedLighting","width":1100,"height":750,
        "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false","--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    status=1
    try:
        from clutter_scene import DenseRig
        from run_sorting import save
        capacity=min(a.count,TRAY_CAPACITY) if a.mode=="demo" else 36
        rig=DenseRig(app,gui,capacity=capacity)
        result=run(a,rig,out,base)
        save(out/"summary.json",result)
        print("FINISHED",out,flush=True)
        status=0
        if gui:
            while app.is_running():
                app.update()
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


if __name__=="__main__":
    main()
