"""Use the accepted clear-view checkpoint; previous observation histories remain reproducible."""
import argparse
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import secrets
import sys
import time
from adaptive_regrasp import save,read,digest,append,training_lock,utc
from train_random_cups import HERE, fit, training_samples, simulate, main as original_main
from random_orders import fixture


def state(root,base,signature):
    samples=[]
    model,name=read(base),"edge_recovery_champion"
    for p in sorted(root.glob("round_*/complete.json")):
        d=p.parent
        meta=read(p)
        if meta["signature"]!=signature:
            continue
        if meta["baseline"]!=name:
            raise ValueError(f"Missing predecessor for {d.name}")
        for f,sha in meta["hashes"].items():
            if digest(d/f)!=sha:
                raise ValueError(f"Changed record in {d.name}: {f}")
        for row in map(json.loads,(d/"training.jsonl").read_text(encoding="utf8").splitlines()):
            samples.extend(training_samples(row))
        if meta["promoted"]:
            model,name=read(d/"candidate.json"),d.name
    return samples,model,name


def next_round(cell,root,camera,retry,base,signature):
    from edge_trials import evaluate, gain, totals
    import numpy as np
    samples,parent,name=state(root,base,signature)
    k=1+max((int(p.name[6:]) for p in root.glob("round_*") if p.name[6:].isdigit()),default=0)
    d=root/f"round_{k:06d}"
    d.mkdir()
    schedule={}
    for j,(split,n) in enumerate((("train",10),("validation",5),("test",5))):
        first=1210000000000+1000*k+100*j
        rng=np.random.default_rng(first)
        counts=[int(c) for _ in range(n//5) for c in rng.permutation([1,2,3,4,5])]
        schedule[split]=[fixture(first+i,c) for i,c in enumerate(counts)]
    save(d/"plan.json",dict(utc=utc(),signature=signature,baseline=name,orders=schedule,prior_samples=len(samples)))
    # Observe from the approved view while recording the outcome of an uncorrected first approach.
    collector=dict(parent,threshold_mm=1.e5)
    train=[simulate(cell,c,camera,retry,collector,"train","collection",d/"training.jsonl") for c in schedule["train"]]
    added=[s for r in train for s in training_samples(r)]
    if not added:
        raise RuntimeError("The camera supplied no new training approaches")
    model=dict(fit(samples+added),clear_stock_view=True)
    save(d/"candidate.json",model)
    sha=digest(d/"candidate.json")
    save(d/"freeze.json",dict(utc=utc(),sha=sha))
    groups={"train":totals(train)}
    for split in ("validation","test"):
        groups[split]=evaluate(cell,camera,retry,parent,model,schedule[split],split,d)
        if split=="validation":
            save(d/"validation.json",dict(utc=utc(),sha=sha,nominated=gain(groups[split]["candidate"],groups[split]["baseline"])))
    assert digest(d/"candidate.json")==sha
    promoted=read(d/"validation.json")["nominated"] and gain(groups["test"]["candidate"],groups["test"]["baseline"])
    assert [r["case"] for r in map(json.loads,(d/"paired.jsonl").read_text(encoding="utf8").splitlines())
            if r["split"]=="test" and r["role"]=="candidate"]==json.loads(json.dumps(schedule["test"]))
    save(d/"complete.tmp",dict(utc=utc(),run=d.name,baseline=name,signature=signature,promoted=promoted,groups=groups,
         new_samples=len(added),cumulative_samples=len(samples)+len(added),hashes={f:digest(d/f) for f in
         ("plan.json","training.jsonl","candidate.json","freeze.json","paired.jsonl","validation.json")}))
    (d/"complete.tmp").replace(d/"complete.json")
    print("COMPLETE",d.name,"champion",d.name if promoted else name,flush=True)


def stop_active(*roots):
    for root in roots:
        if not root.is_dir():
            continue
        try:
            with training_lock(root):
                pass
        except RuntimeError:
            (root/"stop_after_round").touch()
            print("Stopping after the current round:",root,flush=True)
            return
    print("No active random-cup training session.")


def main():
    base=HERE/"models/edge_recovery_champion.json"
    if not base.is_file():
        return original_main()
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--rounds",type=int,default=1)
    mode.add_argument("--continuous",action="store_true")
    mode.add_argument("--stop",action="store_true")
    mode.add_argument("--demo",action="store_true")
    parser.add_argument("--headless",action="store_true")
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--count",type=int,choices=range(1,6))
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    if args.rounds<1 or (not args.demo and any(v is not None for v in (args.count,args.seed,args.checkpoint))):
        parser.error("Use positive rounds; checkpoint, seed and count apply to demos.")
    from edge_trials import SDK,PROJECT,sources
    parent_dir=SDK/"training_lab/runs/cup_handling"
    old=parent_dir/"random_orders"
    root=parent_dir/"random_orders_clear_view"
    if args.stop:
        return stop_active(root,old)
    root.mkdir(exist_ok=True,parents=True)
    old.mkdir(exist_ok=True,parents=True)
    stop=root/"stop_after_round"
    signature=sources()
    signature.update({p.name:digest(p) for p in (Path(__file__),HERE/"train_random_cups.py",base)})
    with ExitStack() as locks:
        if not args.demo:
            try: locks.enter_context(training_lock(old))
            except RuntimeError as err:
                raise SystemExit("Training is already running. Use --stop to finish its current round before starting another.") from err
            locks.enter_context(training_lock(root))
            stop.unlink(missing_ok=True)
        from isaacsim import SimulationApp
        silent=args.headless or not args.demo
        app=SimulationApp({"headless":silent,"width":960,"height":640,"renderer":"RayTracedLighting","extra_args":[
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        code=1
        try:
            from edge_policy import EdgeCupCell
            cell=EdgeCupCell(app,silent,read(PROJECT/"projects/franka_cup_cell/policy.json")["jaw_mm"])
            camera=read(HERE/"models/camera_model.json")
            retry=read(HERE/"models/retry_model.json")["threshold_n"]
            if args.demo:
                if args.checkpoint:
                    model,name=read(args.checkpoint),args.checkpoint.name
                    if model.get("kind") not in {"rgb_fk_regrasp_mm_v1","rgb_fk_position_regrasp_v1"}:
                        raise ValueError("Unexpected checkpoint kind")
                else:
                    _,model,name=state(root,base,signature)
                seed=secrets.randbits(32) if args.seed is None else args.seed
                count=args.count or (1+seed%5)
                r=cell.order(fixture(seed,count),camera,retry,model)
                print("DEMO",name,seed,"passed",r["passed"],"placed",r["placed"],"tips",r["knocked"],flush=True)
                if not silent:
                    while app.is_running(): app.update()
                code=0 if r["passed"] else 2
            else:
                print("New clear-view training history:",root,flush=True)
                k=0
                while args.continuous or k<args.rounds:
                    next_round(cell,root,camera,retry,base,signature)
                    k+=1
                    if stop.exists():
                        stop.unlink()
                        break
                code=0
        except Exception:
            import traceback
            traceback.print_exc()
        finally: app.close(exit_code=code)

if __name__=="__main__":
    main()
