"""Continuous local RGB/contact grasp learning on fresh, variable-size dry orders."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import secrets
import sys
import time
import numpy as np

from adaptive_regrasp import append, digest, metrics, read, save, training_lock, utc
from random_orders import fixture

HERE = Path(__file__).resolve().parent
SIZES = {"train":10, "validation":5, "test":5}


# Earlier rounds used the same observations, geometry, roles and order schedule.
# Their first-approach labels and measured placement outcomes can be reused.
LIFT_ONLY_RUNNER = "d20a40ad3f470256a51def1880587e1ed07edd1bf1ff636d3cbfc5bdf4361562"


def compatible(stored, current):
    return stored == current or stored == dict(current, **{"train_random_cups.py": LIFT_ONLY_RUNNER})


def training_samples(row):
    if row["split"] != "train" or row["role"] != "collection":
        raise ValueError("Only collection orders can supply supervised labels")
    samples = []
    for sample in row["training_samples"]:
        c = row["cups"].get(sample["cup"])
        # Only assign delivery credit to the first approach if it delivered the cup.
        poor_delivery = bool(c and len(c["attempts"]) == 1 and not (c["carry_ok"] and c["stable"]))
        samples.append(dict(sample, poor_delivery=poor_delivery))
    return samples


def fit(samples, *, use_delivery=True):
    if not samples:
        return None
    err = np.array([s["rgb_minus_tcp_mm"] for s in samples])
    target = np.array([s["label_cup_minus_tcp_mm"] for s in samples])
    xy = (np.array([s["observed_xy"] for s in samples]) - [.46,-.15]) / .10
    design = np.column_stack([err,np.ones(len(err)),xy])
    if not np.isfinite(np.c_[design,target]).all():
        raise ValueError("Nonfinite training sample")
    # Fit the residual from the RGB estimate, shrinking weakly observed regions.
    residual = np.linalg.solve(design.T@design + np.diag([1.,1.,1.,4.,4.]),
                               design.T@(target-err))
    residual[:2] += np.eye(2)
    failed = np.array([not s["lifted"] or s["new_tip"] for s in samples])
    delivery = np.array([s.get("poor_delivery", False) for s in samples])
    risk = (failed | delivery) if use_delivery else failed
    radii = np.linalg.norm(err,axis=1)
    def cost(deadband):
        correct = radii >= deadband
        return 8*np.count_nonzero(risk & ~correct) + np.count_nonzero(~risk & correct)
    threshold = min((3.,6.,9.,12.,15.),key=cost)
    result = dict(kind="rgb_fk_position_regrasp_v1", matrix=residual[:3].tolist(),
                position_matrix=residual[3:].tolist(),threshold_mm=threshold,cap_mm=34.,
                training_samples=len(samples),failed_first_attempts=int(failed.sum()))
    if use_delivery:
        result.update(risk_definition="lift_tip_or_first_delivery",
                      additional_delivery_failures=int((delivery & ~failed).sum()))
    return result


def qualifies(candidate,parent):
    return (candidate["passed"] >= parent["passed"] and candidate["tipped"] <= parent["tipped"]
            and candidate["placed"] >= parent["placed"] and
            (candidate["passed"] > parent["passed"] or candidate["tipped"] < parent["tipped"]))


def lineage(root,signature,base):
    samples = []
    champion, name = read(base), "three_cup_champion"
    for p in sorted(root.glob("round_*/complete.json")):
        meta = read(p)
        if not compatible(meta["signature"], signature):
            continue
        d = p.parent
        if meta["parent"] != name:
            raise ValueError(f"Missing champion history before {d.name}")
        for f,sha in meta["hashes"].items():
            if digest(d/f) != sha:
                raise ValueError(f"Stored evidence changed: {d.name}/{f}")
        for line in (d/"train.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError("Unexpected split in training history")
            samples.extend(training_samples(row))
        if meta["promoted"]:
            champion, name = read(d/"candidate.json"),d.name
    return samples,champion,name


def orders(k,split):
    # Unique integers for every split/round; the shuffled block includes every size.
    j = list(SIZES).index(split)
    base = 34000000 + 1000*k + 100*j
    rng = np.random.default_rng([base, 182])
    counts = [int(x) for _ in range(SIZES[split]//5) for x in rng.permutation([1,2,3,4,5])]
    return [fixture(base+i,n) for i,n in enumerate(counts)]


def simulate(cell,case,camera,threshold,model,split,role,path):
    start = time.monotonic()
    row = cell.order(case,camera,threshold,model,collect=split=="train")
    row.update(split=split,role=role,wall_s=round(time.monotonic()-start,3))
    append(path,row)
    print(split,case["seed"],role,"cups",case["count"],"placed",row["placed"],"pass",row["passed"],
          "tips",row["knocked"],flush=True)
    return row


def run_round(root,cell,camera,threshold,signature,base):
    samples,parent,parent_name = lineage(root,signature,base)
    k = 1+max((int(p.name[6:]) for p in root.glob("round_*") if p.is_dir() and p.name[6:].isdigit()),default=0)
    out = root/f"round_{k:06d}"
    out.mkdir()
    schedule = {s:orders(k,s) for s in SIZES}
    save(out/"protocol.json",dict(started=utc(),signature=signature,orders=schedule,parent=parent_name,
         prior_samples=len(samples),risk_definition="lift_tip_or_first_delivery",training="uncorrected first approach; simulator XY labels only in training",
         acceptance="More complete orders or fewer tip orders on EACH split; no regression in orders, tip orders or placed cups."))
    start = time.monotonic()
    train = [simulate(cell,c,camera,threshold,None,"train","collection",out/"train.jsonl") for c in schedule["train"]]
    added = [s for r in train for s in training_samples(r)]
    if not added:
        raise RuntimeError("No measured training approaches in this round; check RGB visibility.")
    candidate = fit(samples+added)
    save(out/"candidate.json",candidate)
    sha = digest(out/"candidate.json")
    save(out/"freeze.json",dict(utc=utc(),candidate_sha=sha,parent=parent_name))
    groups = {"train":metrics(train)}
    for split in ("validation","test"):
        rows = {"candidate":[],"parent":[]}
        for i,c in enumerate(schedule[split]):
            roles = ("candidate","parent") if i%2 else ("parent","candidate")
            for role in roles:
                policy = candidate if role=="candidate" else parent
                rows[role].append(simulate(cell,c,camera,threshold,policy,split,role,out/"paired.jsonl"))
        groups[split] = {role:metrics(r) for role,r in rows.items()}
        if split=="validation":
            save(out/"validation_decision.json",dict(utc=utc(),qualified=qualifies(
                groups[split]["candidate"],groups[split]["parent"]),candidate_sha=sha))
    promoted = read(out/"validation_decision.json")["qualified"] and qualifies(groups["test"]["candidate"],groups["test"]["parent"])
    if digest(out/"candidate.json") != sha:
        raise ValueError("Candidate changed after freeze")
    result = dict(run=out.name,finished=utc(),signature=signature,groups=groups,promoted=promoted,parent=parent_name,
                  new_samples=len(added),cumulative_samples=len(samples)+len(added),wall_s=round(time.monotonic()-start,2),
                  hashes={f:digest(out/f) for f in ("protocol.json","train.jsonl","candidate.json","freeze.json",
                                                    "validation_decision.json","paired.jsonl")})
    save(out/"complete.tmp",result)
    (out/"complete.tmp").replace(out/"complete.json")
    print("ROUND",out.name,"new samples",len(added),"champion",out.name if promoted else parent_name,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rounds",type=int,default=1)
    mode.add_argument("--continuous",action="store_true")
    mode.add_argument("--stop",action="store_true",help="Finish the current round before stopping.")
    mode.add_argument("--demo",action="store_true")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--count",type=int,choices=range(1,6))
    parser.add_argument("--headless",action="store_true")
    parser.add_argument("--checkpoint",type=Path, help="Use an explicit saved champion for a demo.")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    if (args.count is not None or args.seed is not None or args.checkpoint is not None) and not args.demo:
        parser.error("--seed, --count and --checkpoint apply only to --demo")
    sdk = Path(os.environ["ISAAC_PATH"])
    root = sdk/"training_lab/runs/cup_handling/random_orders"
    root.mkdir(parents=True,exist_ok=True)
    stop = root/"stop_after_round"
    if args.stop:
        stop.touch()
        print("Stop requested at the next round boundary.",flush=True)
        return
    project = HERE.parents[2] if (HERE.parents[2]/"projects/franka_cup_orders").exists() else sdk
    for name in ("franka_cup_cell","franka_cup_orders","franka_air_hockey"):
        sys.path.append(str(project/"projects"/name))
    camera_file = HERE/"models/camera_model.json"
    retry = HERE/"models/retry_model.json"
    base = HERE/"models/regrasp_candidate_20261202.json"
    jaw = project/"projects/franka_cup_cell/policy.json"
    dependencies = [Path(__file__),HERE/"random_cup_cell.py",HERE/"random_orders.py",HERE/"adaptive_regrasp.py",
                    HERE/"cell.py",HERE/"vision.py",HERE/"regrasp_cell.py",HERE/"regrasp_policy.py",camera_file,retry,base,jaw,
                    project/"projects/franka_cup_cell/cup_scene.py",project/"projects/franka_cup_orders/order_scene.py",
                    project/"projects/franka_air_hockey/panda_ik.py"]
    signature = {p.name:digest(p) for p in dependencies}
    role_lock = nullcontext() if args.demo else training_lock(root)
    with role_lock:
        if not args.demo and stop.exists():
            stop.unlink()
            print("Cleared previous stop request for a new training session.",flush=True)
        from isaacsim import SimulationApp
        silent = args.headless or not args.demo
        app = SimulationApp({"headless":silent,"width":960,"height":640,"renderer":"RayTracedLighting",
             "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                           "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        code = 1
        try:
            from random_cup_cell import RandomCupCell
            cell = RandomCupCell(app,silent,read(jaw)["jaw_mm"])
            camera,threshold = read(camera_file),read(retry)["threshold_n"]
            if args.demo:
                if args.checkpoint is None:
                    _,champion,name = lineage(root,signature,base)
                else:
                    champion, name = read(args.checkpoint), args.checkpoint.name
                    if champion.get("kind") not in {"rgb_fk_position_regrasp_v1", "rgb_fk_regrasp_mm_v1"}:
                        raise ValueError("Expected a cup grasp correction checkpoint")
                seed = secrets.randbits(32) if args.seed is None else args.seed
                count = 1+seed%5 if args.count is None else args.count
                row = cell.order(fixture(seed,count),camera,threshold,champion)
                print("DEMO",name,seed,count,"passed",row["passed"],"tips",row["knocked"],flush=True)
                if not silent:
                    while app.is_running():
                        app.update()
                code = 0 if row["passed"] else 2
            else:
                completed = 0
                while args.continuous or completed < args.rounds:
                    run_round(root,cell,camera,threshold,signature,base)
                    completed += 1
                    if stop.exists():
                        stop.unlink()
                        print("Stopped after completing the round.",flush=True)
                        break
                code = 0
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            app.close(exit_code=code)


if __name__ == "__main__":
    main()
