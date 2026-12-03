"""Recompute scores from paired layouts, contact traces and the last 36 settling frames."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import numpy as np

from clutter_experience import lines,read
from clutter_stock import spec
from clutter_trials import settled_in, summarize_trays, tray_rows
from run_sorting import evidence


def require(value,message):
    if not value:
        raise ValueError(message)


def audit_run(root):
    protocol=read(root/"protocol.json")
    freeze=read(root/"freeze.json")
    from incremental_sorting import qualifies,rank,total
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest(root/"candidate.json")==freeze["sha"],"Candidate hash")
    require(digest(root/"baseline.json")==protocol["baseline_sha"],"Baseline hash")
    rows=list(lines(root/"scenes.jsonl"))
    used={s for s,_,_ in protocol["train"]+protocol["vision_validation"]}
    val={s for _,s in protocol["calibration"]}
    tests={s for _,s in protocol["held_out"]}
    require(len(used)==len(protocol["train"])+len(protocol["vision_validation"]) and not (used&val or used&tests or val&tests),"Split leakage")
    expected={(n,s,"val_"+role) for n,s in protocol["calibration"] for role in ("baseline","fixed","clear_jaws_v1")}
    if freeze["val_pass"] or protocol["benchmark"]:
        expected.update((n,s,"test_"+role) for n,s in protocol["held_out"] for role in ("baseline","candidate"))
    require(len(rows)==len(expected) and {(r["count"],r["seed"],r["split"]) for r in rows}==expected,"Incomplete pairs")
    paired={}
    attempts=0
    def physical_trays():
        for row in rows:
            n,s,role=row["count"],row["seed"],row["split"]
            path=root/f"{role}_{n}_{s}"
            require(read(path/"scene.json")==row,"Order journal mismatch")
            bounds=protocol.get("count_range")
            require(bounds is None or bounds[0]<=n<=bounds[1],"Order count outside training scope")
            if "tray_count" in row:
                observed=summarize_trays((t for _,t in tray_rows(path,row)),s,role,row["order"])
                require(observed==row,"Order totals differ from physical trays")
            yield from tray_rows(path,row)
    physical_count=0
    for path,r in physical_trays():
        physical_count+=1
        n,s,role=r["count"],r["seed"],r["split"]
        if role.startswith("test_"):
            require((path/"layout.json").stat().st_mtime_ns >= (root/"freeze.json").stat().st_mtime_ns,"Test precedes freeze")
        layout=digest(path/"layout.json")
        require(layout==paired.setdefault((n,s),layout),"Layout differs within pair")
        placed=read(path/"layout.json")
        require(len(placed)==n and set(placed)==set(r["items"]),"Table size or stock identities differ")
        require(not protocol.get("required_item") or protocol["required_item"] in placed,"Required stock variant missing")
        require(read(path/"scene.json")==r,"Scene journal mismatch")
        clean=set()
        events=0
        logs=list(lines(path/"attempts.jsonl")) if r["attempts"] else []
        require(len(logs)==r["attempts"]==len(list(path.glob("trace_*.npz"))),"Missing action")
        for i,log in enumerate(logs):
            with np.load(path/f"trace_{i:02}.npz",allow_pickle=False) as file:
                tr=file["frames"]
                names=file["names"].tolist()
            require(tr.shape[1:]==(n,9) and set(names)==set(r["items"]) and np.isfinite(tr).all() and
                    np.all(np.diff(tr[:,:,0],axis=0)==1),"Invalid physics frames")
            op=log["opening"]
            lifted=((tr[:op,:,7:9].min(axis=2)>.025)&(tr[:op,:,3]>.21)).sum(axis=0)>=6
            require({name for name,b in zip(names,lifted) if b}==set(log["lifted"]),"Lift mismatch")
            moved=set()
            for j,name in enumerate(names):
                if lifted[j]:
                    ev=evidence(name,log["bin"],tr[:,j],log["start"],op,size_mm=spec(name)[1:])
                    if lifted.sum()==1 and ev["dynamic"] and ev["settled"] and spec(name)[0]==log["bin"]:
                        clean.add(name)
                elif name!=log["matched"] and tr[0,j,2]<=.05 and np.linalg.norm(tr[:,j,1:3]-tr[0,j,1:3],axis=1).max()>.010:
                    moved.add(name)
            require(moved==set(log["neighbours_over_10mm"]),"Neighbour mismatch")
            events+=len(moved)
        attempts+=len(logs)
        with np.load(path/"settle.npz",allow_pickle=False) as file:
            frames=file["frames"]
            names=file["names"].tolist()
        require(frames.shape==(36,n,9) and set(names)==set(r["items"]) and np.isfinite(frames).all() and
                np.all(np.diff(frames[:,:,0],axis=0)==1),"Final frames")
        correct=strict=wrong=0
        for j,name in enumerate(names):
            kind=spec(name)[0]
            ok=settled_in(frames[:,j],name,kind)
            missed=settled_in(frames[:,j],name,"box" if kind=="round" else "round")
            correct+=ok
            wrong+=missed
            strict+=int(ok and name in clean)
        require((correct,strict,wrong,events)==(r["correct"],r["strict"],r["wrong"],r["neighbour_events"]),"Physics score mismatch")
    v={role:[r for r in rows if r["split"]=="val_"+role] for role in ("baseline","fixed","clear_jaws_v1")}
    choice=max(("fixed","clear_jaws_v1"),key=lambda role:rank(v[role],v["baseline"]))
    require(choice==freeze["selected"] and qualifies(v[choice],v["baseline"])==freeze["val_pass"] and
            {k:total(x) for k,x in v.items()}==freeze["validation"],"Validation selection mismatch")
    return dict(tables=len(rows),physical_trays=physical_count,matched_layouts=len(paired),verified_attempts=attempts,freeze_utc=freeze["utc"],
                candidate_sha=freeze["sha"],paired_layouts_and_contact_scores_verified=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    print(json.dumps(audit_run(p.parse_args().run),indent=2))
