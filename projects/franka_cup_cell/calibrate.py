"""Paired grip calibration followed by fresh, fixed tests of the selected setting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

SRC=Path(__file__).resolve().parent
TRAIN=(12011,12012)
TEST=(13011,13012,13013)
JAWS=(26.,30.)


def save(path, data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def trial(spec):
    sdk, folder, seed, jaw, policy = spec
    cmd=[str(sdk/"python.bat"),"-B","-u",str(SRC/"run_cell.py"),"--headless",
         "--seed",str(seed),"--out",str(folder)]
    cmd+=["--jaw-mm",str(jaw)] if policy is None else ["--policy",str(policy)]
    with folder.with_suffix(".log").open("x",encoding="utf8") as log:
        subprocess.run(cmd,cwd=sdk,stdout=log,stderr=subprocess.STDOUT,check=True)
    r=json.loads((folder/"result.json").read_text("utf8"))
    assert r["seed"]==seed and r["command_per_finger_mm"]==jaw
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=(1,2),default=1)
    args=p.parse_args()
    sdk=args.sdk.resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    source_hashes={n:hashlib.sha256((SRC/n).read_bytes()).hexdigest()
                   for n in ("run_cell.py","cup_scene.py","calibrate.py")}
    save(out/"protocol.json",dict(train=TRAIN,test=TEST,command_per_finger_mm=JAWS,
         select="most fully successful cycles, then lowest mean per-finger normal force across both carries",
         captures="finger contact, actual cup pose and individual water positions every 0.05 physical seconds",
         source_sha256=source_hashes))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        training=list(pool.map(trial,[(sdk,out/f"train_{seed}_{int(j)}",seed,j,None) for seed in TRAIN for j in JAWS]))
        ranking=[]
        for j in JAWS:
            cases=[r for r in training if r["command_per_finger_mm"]==j]
            force=[r[k]["mean_normal_per_finger_N"] for r in cases for k in ("empty_carry","full_carry")]
            mean_force=sum(force)/len(force) if all(v is not None for v in force) else None
            ranking.append(dict(jaw_mm=j,passes=sum(r["passed"] for r in cases),mean_finger_N=mean_force))
        selected=min(ranking,key=lambda r:(-r["passes"],r["mean_finger_N"] if r["mean_finger_N"] is not None else float("inf")))
        if not selected["passes"]:
            save(out/"summary.json",dict(ranking=ranking,training=training,test=[],status="no feasible training setting"))
            return
        jaw=selected["jaw_mm"]
        policy=out/"policy.json"
        save(policy,dict(kind="cup_cell_contact_grip_v1",jaw_mm=jaw,train_seeds=TRAIN,
                         frozen_utc=datetime.now(timezone.utc).isoformat()))
        frozen=hashlib.sha256(policy.read_bytes()).hexdigest()
        test=list(pool.map(trial,[(sdk,out/f"test_{seed}",seed,jaw,policy) for seed in TEST]))
    assert hashlib.sha256(policy.read_bytes()).hexdigest()==frozen
    assert all(r["source_sha256"][n]==source_hashes[n] for r in training+test for n in ("run_cell.py","cup_scene.py"))
    save(out/"summary.json",dict(ranking=ranking,training=training,test=test,policy_sha256=frozen,
                                 test_passes=sum(r["passed"] for r in test),status="completed"))


if __name__=="__main__":
    main()
