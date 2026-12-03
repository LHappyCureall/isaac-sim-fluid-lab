"""Offline incremental training, paired Isaac Sim evaluation and guarded local model promotion."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import time
import traceback

import numpy as np

HERE=Path(__file__).resolve().parent
MODEL=HERE/"clutter_model.json"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


@contextmanager
def exclusive(root):
    # The OS releases the lock even after a terminated training process.
    import msvcrt
    with (root/".clutter_iteration.lock").open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Another incremental training round is active") from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def total(rows):
    keys=("strict","correct","wrong","neighbour_events","attempts","count")
    return {**{k:sum(r[k] for r in rows) for k in keys},"orders":sum(r["strict"]==r["count"] for r in rows),
            "tables":len(rows),"wall_s":round(sum(r["wall_s"] for r in rows),2)}


def qualifies(new,old):
    if sorted((r["count"],r["seed"]) for r in new)!=sorted((r["count"],r["seed"]) for r in old):
        return False
    a,b=total(new),total(old)
    if a["strict"]<=b["strict"] or a["orders"]<b["orders"] or a["wrong"]>b["wrong"] or a["neighbour_events"]>b["neighbour_events"]:
        return False
    for n in {r["count"] for r in old}:
        x=total([r for r in new if r["count"]==n])
        y=total([r for r in old if r["count"]==n])
        if not x["tables"] or x["tables"]!=y["tables"] or x["correct"]<y["correct"] or x["strict"]<y["strict"]:
            return False
    return True


def rank(rows,base):
    t=total(rows)
    return (qualifies(rows,base),t["orders"],t["strict"],t["correct"],-t["wrong"],-t["neighbour_events"])


def classifier(observations,parent,validation):
    from clutter_stock import STOCK
    from clutter_vision import infer
    unique={}
    def add(v):
        key=(tuple(v["shape"]),v["bin"],v["height_mm"])
        unique[key]=v
    for row in parent["vision"]["training"]:
        add(row)
    for row in observations:
        kind,_,_,h=STOCK[row["name"]]
        add(dict(shape=row["shape"],bin=kind,height_mm=h))
    rows=list(unique.values())
    matrix=np.array([r["shape"] for r in rows])
    scale=np.maximum(np.std(matrix,axis=0),[.025,.065,.15,.04,.025,.20,1.5])
    settings=[]
    best=None
    best_correct=-1
    for name,weights in [("uniform",[1]*7),("outline_depth",[1.4,.9,.65,1.1,1.4,.85,1.25])]:
        for k in (3,5,7):
            v=dict(training=rows,k=k,scale=(scale/weights).tolist())
            correct=sum(infer(row,v,matrix)[0]==STOCK[row["name"]][0] for row in validation)
            settings.append(dict(metric=name,k=k,correct=correct))
            if correct>best_correct:
                best,best_correct=v,correct
    old_correct=sum(infer(row,parent["vision"])[0]==STOCK[row["name"]][0] for row in validation)
    return best,dict(cached_parent=len(parent["vision"]["training"]),unique_samples=len(rows),validation=len(validation),
                     correct=best_correct,baseline_correct=old_correct,settings=settings)


def execute(a,root,out):
    from clutter_counts import TRAY_CAPACITY,counts_for_round,deployment_path
    from clutter_experience import SCHEMA,read,gather_history,capture
    from clutter_trials import play
    from isaacsim import SimulationApp
    history,hard,used,action_labels,sources=gather_history(root)
    seed=a.seed if a.seed is not None else secrets.randbelow(999_000_000)
    train_sizes,vision_sizes,val_sizes,test_sizes=counts_for_round(a.bounds,seed)
    train=[(seed+i,n,i<4) for i,n in enumerate(train_sizes)]
    vision=[(seed+20+i,n,False) for i,n in enumerate(vision_sizes)]
    val=[(n,seed+40+i) for i,n in enumerate(val_sizes)]
    tests=[(n,seed+60+i) for i,n in enumerate(test_sizes)]
    seeds={s for s,_,_ in train+vision}|{s for _,s in val+tests}
    if seeds&used or seed<0:
        raise ValueError("This seed range overlaps a previous round or is negative. Omit --seed for a fresh round.")
    capacity=min(TRAY_CAPACITY,max(train_sizes+vision_sizes+val_sizes+test_sizes))
    deployment=deployment_path(root,MODEL,a.bounds,a.item)
    incumbent=deployment if deployment.is_file() else MODEL
    shutil.copyfile(incumbent,out/"baseline.json")
    baseline=read(out/"baseline.json")
    parent_sha=sha(out/"baseline.json")
    write(out/"protocol.json",dict(start=stamp(),seed=seed,seeds=sorted(seeds),train=train,vision_validation=vision,
          calibration=val,held_out=tests,count_range=a.bounds,required_item=a.item,baseline_file=incumbent.name,
          tray_capacity=TRAY_CAPACITY,feed="Successive reset trays and empty bins. All trays count toward the order.",
          deployment_file=deployment.name,history_sources=sources,hard_objects=dict(hard),historical_action_labels=action_labels,
          baseline_sha=parent_sha,schema=SCHEMA,benchmark=a.benchmark,collect_only=a.collect_only,
          gate="Each split: strict count improves; all-strict orders do not fall; wrong bins and neighbour events do not rise; strict and correct counts do not fall at any evaluated count.",
          sources={n:sha(HERE/n) for n in ("clutter_vision.py","clutter_scene.py","clutter_stock.py","clutter_trials.py",
                "clutter_experience.py","clutter_counts.py","incremental_sorting.py","clutter_incremental_policy.py","sort_scene.py","run_sorting.py")}))
    print("TABLE SIZES: training",train_sizes,"camera validation",vision_sizes,"physics validation",val_sizes,"held out",test_sizes,flush=True)
    print("ROUND",out,"reused",len(history),"label-verified historical action views",action_labels,flush=True)
    app=SimulationApp({"headless":True,"renderer":"RayTracedLighting","width":1100,"height":750,"extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false","--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    status=1
    try:
        from clutter_scene import DenseRig
        rig=DenseRig(app,False,capacity=capacity)
        new,coverage=capture(rig,train,hard,item=a.item)
        if len(new)<min(50,(sum(train_sizes)+1)//2):
            raise RuntimeError("Too few reliable new camera labels")
        write(out/"collection.json",dict(schema=SCHEMA,rows=new,coverage=coverage))
        if a.collect_only:
            write(out/"summary.json",dict(mode="collect",new_samples=len(new),promoted=False))
            print("COLLECTION SAVED",len(new),out,flush=True)
        else:
            val_obs,cov=capture(rig,vision,None,item=a.item)
            if len(val_obs)<min(40,(sum(vision_sizes)+1)//2):
                raise RuntimeError("Too few reliable validation labels")
            vis,cam=classifier(history+new,baseline,val_obs)
            cam.update(new_samples=len(new),historical_action_labels=action_labels,coverage=cov)
            write(out/"vision_validation.json",dict(camera=cam,observations=val_obs))
            print("VISION",len(new),"new;",cam["unique_samples"],"unique; validation",cam["baseline_correct"],"->",cam["correct"],"/",len(val_obs),flush=True)
            candidates={grasp:dict(version="clutter_incremental1",order=baseline["order"],
                        vision=vis,release_y=baseline["release_y"],grasp=grasp) for grasp in ("fixed","clear_jaws_v1")}
            roles={"baseline":baseline,**candidates}
            rows={k:[] for k in roles}
            for i,(n,s) in enumerate(val):
                names=list(roles)
                for role in names[i:]+names[:i]:
                    rows[role].append(play(rig,n,s,roles[role],"val_"+role,out,item=a.item))
            selected=max(candidates,key=lambda k:rank(rows[k],rows["baseline"]))
            val_pass=qualifies(rows[selected],rows["baseline"])
            write(out/"candidate.json",candidates[selected])
            frozen=sha(out/"candidate.json")
            write(out/"freeze.json",dict(utc=stamp(),sha=frozen,selected=selected,val_pass=val_pass,
                  validation={k:total(v) for k,v in rows.items()}))
            print("FROZEN",selected,"validation gate",val_pass,flush=True)
            held={"baseline":[],"candidate":[]}
            if val_pass or a.benchmark:
                for i,(n,s) in enumerate(tests):
                    for role in (("baseline","candidate") if i in (0,3) else ("candidate","baseline")):
                        m=baseline if role=="baseline" else candidates[selected]
                        held[role].append(play(rig,n,s,m,"test_"+role,out,item=a.item))
            test_pass=bool(held["candidate"]) and qualifies(held["candidate"],held["baseline"])
            if sha(out/"candidate.json")!=frozen or sha(out/"baseline.json")!=parent_sha:
                raise RuntimeError("Frozen model mismatch")
            from audit_sorting_pairs import audit_run
            audit=audit_run(out)
            write(out/"audit.json",audit)
            promoted=False
            if val_pass and test_pass and not a.no_promote:
                if sha(incumbent)!=parent_sha or (incumbent!=deployment and deployment.exists()):
                    raise RuntimeError("Local model changed externally; candidate kept in run")
                deployment.parent.mkdir(parents=True,exist_ok=True)
                pending=out/"promote.tmp"
                shutil.copyfile(out/"candidate.json",pending)
                os.replace(pending,deployment)
                promoted=True
            summary=dict(camera=cam,selected=selected,val_pass=val_pass,test_pass=test_pass,promoted=promoted,
                         candidate_sha=frozen,baseline_sha=parent_sha,count_range=a.bounds,required_item=a.item,deployment_file=deployment.name,
                         validation={k:total(v) for k,v in rows.items()},
                         test={k:{n:total([r for r in v if r["count"]==n]) for n in sorted(set(test_sizes))} for k,v in held.items()})
            write(out/"summary.json",summary)
            print("COMPLETE",out,"promoted",promoted,flush=True)
        status=0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


def main():
    from clutter_counts import add_table_options,table_bounds
    parser=argparse.ArgumentParser(description=__doc__)
    add_table_options(parser)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--benchmark",action="store_true",help="Run held-out pairs even when validation fails; promotion still requires both gates")
    parser.add_argument("--collect-only",action="store_true",help="Save ten fresh labelled layouts for a later full round")
    parser.add_argument("--no-promote",action="store_true",help="Evaluate and save without switching the local demo")
    a=parser.parse_args()
    a.bounds=table_bounds(parser,a)
    if a.seed is not None and a.seed<0:
        parser.error("Seed must be non-negative")
    if a.collect_only and a.benchmark:
        parser.error("Choose either collection or full benchmarking")
    sdk=Path(os.environ["ISAAC_PATH"])
    workspace=next((p for p in HERE.parents if (p/"training_lab/tabletop_sorting/sort_vision.py").is_file()),sdk)
    for path in ("projects/franka_cup_cell","projects/franka_air_hockey","training_lab/cup_handling/vision_training"):
        sys.path.append(str(workspace/path))
    root=sdk/"training_lab/runs/tabletop_sorting"
    root.mkdir(parents=True,exist_ok=True)
    with exclusive(root):
        out=root/("clutter_increment_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir()
        return execute(a,root,out)


if __name__=="__main__":
    sys.exit(main())
