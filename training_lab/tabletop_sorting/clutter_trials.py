"""One closed-loop sorting order. PhysX body identities are confined to the referee."""
from collections import Counter
import json
import math
import time

import numpy as np
from PIL import Image
from clutter_stock import STOCK, include_item, layout, names_for
from clutter_vision import associate, choose, observe
from run_sorting import DT, evidence, inside, save


def record(path,row):
    with path.open("a",encoding="utf8") as stream:
        stream.write(json.dumps(row,allow_nan=False)+"\n")


def order(count,seed,item=None):
    rng=np.random.default_rng(seed)
    return layout(include_item(names_for(count,rng),item,rng),seed,True)


def referee(rig,views,names):
    poses=rig.bodies.get_transforms()[[rig.names.index(n) for n in names],:3]
    return associate(views,names,poses)


def settled_in(frames,name,kind):
    return all(inside(name,r[1:4],kind) and np.linalg.norm(r[4:7])<.035 and max(r[7:])<.015 for r in frames)


def play(rig,count,seed,model,split,out,limit=None,*,item=None):
    start_wall=time.monotonic()
    room=out/f"{split}_{count}_{seed}"
    room.mkdir()
    items=order(count,seed,item)
    if len(items)!=count:
        raise ValueError(f"Expected {count} stock objects; placed {len(items)}")
    save(room/"layout.json",items)
    rig.reset(items)
    indices={n:rig.names.index(n) for n in items}
    original=rig.bodies.get_transforms().copy()
    elevated=[n for n,j in indices.items() if original[j,2]>.112+STOCK[n][3]/2000]
    history=[]
    seen=set()
    clean=set()
    moved=set()
    lanes=Counter()
    attempts=0
    events=0
    feature_matrix=np.array([row["shape"] for row in model["vision"]["training"]])
    for step in range(limit or math.ceil(count*1.35)):
        rgb,depth=rig.image()
        views=observe(rgb,depth)
        matches=referee(rig,views,list(items))
        seen.update(n for _,n,_ in matches)
        if step==0:
            initial_seen=len(seen)
            initially_visible=sorted(seen)
            Image.fromarray(rgb).save(room/"initial_rgb.png")
        action=choose(views,model["vision"],model["order"],history,feature_matrix)
        if action is None:
            break
        idx,(kind,height,confidence)=action
        view=views[idx]
        intended=next((n for i,n,_ in matches if i==idx),None)
        xy=view["xy"]
        height_m=float(np.clip(view["z"]-.48*height/1000,.111,.195))
        lane=(0.,-.032,.032,-.052,.052,-.016,.016)[lanes[kind]%7]
        lanes[kind]+=1
        yaw=0.
        if model.get("grasp")=="clear_jaws_v1":
            from clutter_incremental_policy import pick_angle
            yaw=pick_angle(views,idx)
        tr,begin,opened,applied=rig.toss(None,xy,kind,model["release_y"][kind],lane,0,None,pick_z=height_m,pick_yaw=yaw)
        grabbed=[n for n,j in indices.items() if np.count_nonzero(
            (tr[:opened,j,7:9].min(axis=1)>.025)&(tr[:opened,j,3]>.21))>=6]
        findings={}
        for n in grabbed:
            ev=evidence(n,kind,tr[:,indices[n],:],begin,applied,size_mm=STOCK[n][1:])
            findings[n]=ev
            if len(grabbed)==1 and kind==STOCK[n][0] and ev["dynamic"] and ev["settled"]:
                clean.add(n)
        neighbours=[]
        for n,j in indices.items():
            if n in grabbed or n==intended or tr[0,j,2]>.05:
                continue
            if np.linalg.norm(tr[:,j,1:3]-tr[0,j,1:3],axis=1).max()>.010:
                neighbours.append(n)
        moved.update(neighbours)
        events+=len(neighbours)
        attempts+=1
        history.append(np.array(xy))
        log=dict(step=step,visible=len(views),matched=intended,xy=xy,z=height_m,bin=kind,confidence=float(confidence),
                 lifted=grabbed,neighbours_over_10mm=neighbours,evidence=findings,start=begin,opening=opened)
        log.update(shape=view["shape"],yaw_rad=float(yaw),
                   match_error_mm=next((1000*e for i,_,e in matches if i==idx),None))
        record(room/"attempts.jsonl",log)
        # Batched trace includes all active bodies, including failed lifts and disturbed neighbours.
        ids=list(indices)
        np.savez_compressed(room/f"trace_{step:02}.npz",names=ids,frames=tr[:,list(indices.values()),:].astype(np.float32))
        if attempts%8==0:
            print(split,count,seed,"attempt",attempts,"clean so far",len(clean),flush=True)
    rgb,depth=rig.image()
    seen.update(n for _,n,_ in referee(rig,observe(rgb,depth),list(items)))
    Image.fromarray(rgb).save(room/"final_rgb.png")
    rig.watch=None
    rig.trace=[]
    rig.move(.4,rig.park,.04)
    frames=np.array(rig.trace)
    rig.trace=None
    np.savez_compressed(room/"settle.npz",names=list(indices),
                        frames=frames[-36:,list(indices.values()),:].astype(np.float32))
    final={}
    for n,j in indices.items():
        target=STOCK[n][0]
        other="round" if target=="box" else "box"
        location="correct" if settled_in(frames[-36:,j],n,target) else (
            "wrong" if settled_in(frames[-36:,j],n,other) else "unsettled_or_outside")
        final[n]=dict(location=location,strict=location=="correct" and n in clean,
                      seen=n in seen,final_xyz=frames[-1,j,1:4].tolist())
    row=dict(split=split,seed=seed,count=count,order=model["order"],initial_seen=initial_seen,ever_seen=len(seen),
             elevated_after_settle=len(elevated),initially_visible=initially_visible,elevated_names=elevated,
             attempts=attempts,strict=sum(v["strict"] for v in final.values()),
             correct=sum(v["location"]=="correct" for v in final.values()),wrong=sum(v["location"]=="wrong" for v in final.values()),
             neighbour_events=events,distinct_neighbours=sorted(moved),items=final,
             physics_s=round(rig.tick*DT,3),wall_s=round(time.monotonic()-start_wall,3))
    save(room/"scene.json",row)
    record(out/"scenes.jsonl",row)
    print("TABLE",split,count,seed,{k:row[k] for k in ("strict","correct","wrong","attempts","neighbour_events","wall_s")},flush=True)
    return row
