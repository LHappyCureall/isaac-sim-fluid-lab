"""Load reusable labelled observations and identify old failures without inventing missing image features."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from clutter_counts import feed_trays
from clutter_stock import STOCK, include_item, layout, names_for, spec, variant
from clutter_trials import referee, tray_rows
from clutter_vision import observe

SCHEMA="clutter7_rgbd_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def gather_history(root):
    rows={}
    difficult=Counter()
    reserved=set()
    action_labels=0
    sources=[]
    for directory in sorted(root.glob("clutter_*")):
        protocol=directory/"protocol.json"
        if protocol.is_file():
            plan=read(protocol)
            if "seeds" in plan:
                reserved.update(plan["seeds"])
            else:
                reserved.update(plan.get("train_seeds",[]))
                reserved.update(plan.get("vision_validation",[]))
                for key in ("order_calibration","test"):
                    reserved.update(s for _,s in plan.get(key,[]))
        summary=directory/"summary.json"
        collection=directory/"collection.json"
        if collection.is_file():
            data=read(collection)
            if data.get("schema")!=SCHEMA:
                continue
            for row in data["rows"]:
                rows[(row["layout"],row.get("instance",row["name"]),"initial")]=row
            sources.append(directory.name)
        legacy=directory/"camera_samples.json"
        if legacy.is_file() and summary.is_file() and protocol.is_file() and plan.get("mode")=="train":
            for row in read(legacy)["train"]:
                rows[(row["layout"],row["name"],"initial")]=row
            sources.append(directory.name)
        if not summary.is_file():
            continue
        journal=directory/"scenes.jsonl"
        scenes=list(lines(journal)) if journal.is_file() else []
        if not scenes:
            demo=read(summary)
            if all(k in demo for k in ("split","count","seed","items")):
                scenes=[demo]
        def physical_trays():
            for order in scenes:
                order_seed = order["seed"]
                reserved.add(order_seed)
                room = directory/f"{order['split']}_{order['count']}_{order_seed}"
                yield from tray_rows(room, order)
        for room,scene in physical_trays():
            seed=scene["seed"]
            reserved.add(seed)
            actions=room/"attempts.jsonl"
            if not actions.is_file():
                continue
            for row in lines(actions):
                name=row["matched"]
                if not name or variant(name) not in STOCK:
                    continue
                stock_name=variant(name)
                wrong=row["bin"]!=spec(name)[0]
                disturbed=bool(row["neighbours_over_10mm"])
                if row["lifted"]==[name] and wrong:
                    difficult[stock_name]+=3
                if disturbed or not row["lifted"]:
                    difficult[stock_name]+=1
                if not (wrong or disturbed or not row["evidence"].get(name,{}).get("dynamic")):
                    continue
                if row["lifted"]!=[name] or "shape" not in row or row.get("match_error_mm") is None or row["match_error_mm"]>8:
                    continue
                feature=row["shape"]
                if len(feature)!=7 or not np.isfinite(feature).all():
                    continue
                key=(seed,name,tuple(round(x,6) for x in feature))
                if key not in rows:
                    rows[key]=dict(layout=seed,name=stock_name,instance=name,shape=feature)
                    action_labels+=1
    return list(rows.values()),difficult,reserved,action_labels,sources


def ordered_layout(count,seed,difficult=None,item=None):
    rng=np.random.default_rng(seed)
    if difficult and count > len(STOCK):
        # All variants already occur once. Use hard variants for the remaining copies.
        extra = count - len(STOCK)
        ranked = [n for n,_ in difficult.most_common() if n in STOCK]
        other = [n for n in STOCK if n not in ranked]
        repeated = (ranked + rng.permutation(other).tolist())[:extra]
        names = rng.permutation([*STOCK, *(f"{n}__2" for n in repeated)]).tolist()
    elif difficult:
        top=[n for n,_ in difficult.most_common(12)]
        forced=list(rng.choice(top,min(8,len(top),count),replace=False))
        others=[n for n in STOCK if n not in forced]
        names=forced+list(rng.choice(others,count-len(forced),replace=False))
    else:
        names=names_for(count,rng)
    return layout(include_item(names,item,rng),seed,True)


def capture(rig,work,difficult,item=None):
    rows=[]
    coverage=[]
    batches = ((root, total, index, seed, count, focused)
               for root, total, focused in work
               for index, (count, seed) in enumerate(feed_trays(total, root), 1))
    for root,total,index,seed,count,focused in batches:
        items=ordered_layout(count,seed,difficult if focused else None,item)
        rig.reset(items)
        rgb,depth=rig.image()
        views=observe(rgb,depth)
        names=list(items)
        positions=rig.bodies.get_transforms()[[rig.names.index(n) for n in names],:3]
        tops=positions[:,2]+np.array([spec(n)[3] for n in names])/2000
        matches=referee(rig,views,names)
        kept=0
        for i,n,err in matches:
            v=views[i]
            costs=np.linalg.norm(positions[:,:2]-v["xy"],axis=1)+.8*np.abs(tops-v["z"])
            j=names.index(n)
            if err>.009 or abs(tops[j]-v["z"])>.011 or np.delete(costs,j).min(initial=np.inf)<costs[j]+.006:
                continue
            rows.append(dict(layout=seed,name=variant(n),instance=n,shape=v["shape"],xy_error_mm=float(err*1000)))
            kept+=1
        coverage.append(dict(seed=seed,count=count,order_seed=root,order_count=total,tray_index=index,
                             matched=len(matches),trusted=kept,focused=focused))
    return rows,coverage
