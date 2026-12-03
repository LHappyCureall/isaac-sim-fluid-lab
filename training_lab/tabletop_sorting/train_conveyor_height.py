"""Fit measured RGB-D height plus contour on logged training feeds and test fresh live orders."""
import argparse
from datetime import datetime
from itertools import product
import json
from pathlib import Path
import secrets
import shutil
import traceback

import numpy as np

from conveyor_general_training import SOURCES, check_order, gate, rates, utc
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import default_model, setup_paths
from train_conveyor_shape_vision import STOCK_44, all_recipes, check_labels
from train_conveyor_sorting import order


REFERENCE_Z_M = .118
CAMERA_FLOORS = np.array([.025, .065, .15, .040, .025, .20, 1.5, 1.0])
FAMILY_WEIGHTS = np.array([1.45, 1.15, 1., 1.45, 1.25, .85, .60])
FIRST = "conveyor_general_vision_20261203_192338_037326"


def collect_labels(folder):
    labels = [json.loads(line) for line in (folder / "labels.jsonl").read_text().splitlines()]
    check_labels(labels, folder)
    picks = {r["piece"]: r for r in map(json.loads, (folder / "picks.jsonl").read_text().splitlines())}
    if len(labels) != len(STOCK_44) or {r["name"] for r in labels} != set(STOCK_44):
        raise ValueError(f"Incomplete labeled calibration order {folder}")
    observations = []
    for label in labels:
        pick = picks[label["piece"]]
        measured_mm = 1000 * (pick["camera_top_m"] - REFERENCE_Z_M)
        if not np.isfinite(measured_mm) or not 1 <= measured_mm <= 65:
            raise ValueError("Invalid camera measurement")
        expected, _, _, nominal_mm = STOCK_44[label["name"]]
        observations.append(dict(name=label["name"], shape=label["shape"]+[measured_mm], bin=expected,
                                 height_mm=nominal_mm))
    return observations


def score(vision, groups):
    # Match the deployed weighted k-NN vote. Each group is one independent physical feed.
    matrix = np.array([r["shape"] for r in vision["training"]])
    rounded = np.array([r["bin"] == "round" for r in vision["training"]])
    nominal = np.array([r["height_mm"] for r in vision["training"]])
    scores, misses, heights = [], [], []
    for rows in groups:
        good = 0
        for row in rows:
            distance = np.linalg.norm((matrix - row["shape"][:matrix.shape[1]]) / vision["scale"], axis=1)
            idx = np.argsort(distance)[:vision["k"]]
            weights = 1 / (.25 + distance[idx])
            vote = weights[rounded[idx]].sum()/weights.sum()
            correct = ("round" if vote >= .5 else "box") == row["bin"]
            good += int(correct)
            if not correct:
                misses.append(row["name"])
            heights.append(abs(np.average(nominal[idx], weights=weights) - row["height_mm"]))
        scores.append(good)
    return dict(correct=sum(scores), by_order=scores, misses=misses, height_mae_mm=float(np.mean(heights)))


def fit(train_groups, val_groups):
    def model(groups, weight, k):
        rows = [r for group in groups for r in group]
        samples = [{key: r[key] for key in ("shape", "bin", "height_mm")} for r in rows]
        matrix = np.array([r["shape"] for r in samples])
        scale = np.maximum(matrix.std(axis=0), CAMERA_FLOORS) / np.append(FAMILY_WEIGHTS, weight)
        return dict(training=samples, scale=scale.tolist(), k=k, height_reference_z_m=REFERENCE_Z_M)

    best, settings = None, []
    for weight, k in product((.5, 1., 2., 4., 8.), (1, 3, 5)):
        fitted = model(train_groups, weight, k)
        calibration = score(fitted, val_groups)
        cv = [score(model([g for j,g in enumerate(train_groups) if j != i], weight, k), [group])["correct"]
              for i, group in enumerate(train_groups)]
        key = (calibration["correct"], min(calibration["by_order"]), sum(cv), min(cv), -calibration["height_mae_mm"])
        result = dict(height_weight=weight, k=k, calibration=calibration, leave_one_order_out=cv)
        settings.append(result)
        if best is None or key > best:
            best, selected, winner = key, result, fitted
    return winner, selected, settings


def train(runs, base, models, source_run, seed):
    a = runs / FIRST
    folders = [(a, "active"), (source_run, "previous")]
    training, calibration, evidence = [], [], {}
    for root, role in folders:
        if not (root/"summary.json").is_file():
            raise ValueError(f"Physical collection is incomplete at {root}")
        for split in ("train_a", "train_b", "camera_validation"):
            folder = root / (split + "_" + role)
            rows = collect_labels(folder)
            (calibration if split == "camera_validation" else training).append(rows)
            evidence[root.name + "/" + folder.name] = {
                name: sha(folder / name) for name in ("labels.jsonl", "picks.jsonl")}
    incumbent = default_model(runs, base)
    parent_file = source_run / "candidate.json"
    parent_sha = sha(parent_file)
    if parent_sha != json.loads((source_run/"freeze.json").read_bytes())["candidate_sha256"]:
        raise ValueError("Parent checkpoint mismatch")
    active_sha = sha(incumbent)
    parent = json.loads(parent_file.read_bytes())
    seeds = {stage: seed+i for i,stage in enumerate(("validation","test_a","test_b"))}
    used = set()
    for path in runs.glob("conveyor_*/protocol.json"):
        old = json.loads(path.read_bytes()).get("seeds", {})
        used.update(old.values() if isinstance(old, dict) else old)
    for path in runs.glob("conveyor_*/summary.json"):
        used.add(json.loads(path.read_bytes()).get("seed"))
    if used.intersection(seeds.values()):
        raise ValueError("An order seed was previously used.")
    directory = runs / ("conveyor_height_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    files = (*SOURCES, "train_conveyor_shape_vision.py", "conveyor_shape_classifier.py", Path(__file__).name)
    sources = {name: sha(Path(__file__).with_name(name)) for name in files}
    shutil.copyfile(incumbent, directory/"active.json")
    shutil.copyfile(parent_file, directory/"previous.json")
    write(directory/"protocol.json", dict(created_utc=utc(), seeds=seeds, sources=sources, input_hashes=evidence,
        training_labels=176, calibration_labels=88, evaluation_orders=8, evaluation_attempts=352, previous_sha256=parent_sha, active_sha256=active_sha,
        feature="Single measured RGB-D top surface height relative to a fixed belt reference, millimetres. Keep seven optical features and motion.",
        selection="Rank 15 classifiers by total and worst-order correct on two camera calibration feeds, then leave-one-training-order-out total and worst correct, then calibration height MAE. Freeze before any fresh evaluation.",
        promotion="All pieces strict and clear + >=3% more correct/sim minute versus default on every evaluation pair. No regression in strict or correct versus previous on either shared test."))
    candidate_vision, selected, grid = fit(training, calibration)
    previous_score = score(parent["vision"], calibration)
    write(directory/"candidate.json", {**parent, "vision":candidate_vision})
    candidate_sha = sha(directory/"candidate.json")
    write(directory/"freeze.json", dict(frozen_utc=utc(), candidate_sha256=candidate_sha, previous_sha256=parent_sha,
          active_sha256=active_sha, selection=selected, parent_calibration=previous_score, grid=grid))
    print("HEIGHT FROZEN", directory, candidate_sha, selected, flush=True)

    from isaacsim import SimulationApp
    app = SimulationApp({"headless":True,"renderer":"RayTracedLighting","extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    status = 1
    try:
        from conveyor_general_stock import EXTRA_STOCK
        from conveyor_sorting_scene import ConveyorRig
        rig = ConveyorRig(app, False, extra_parts=EXTRA_STOCK)
        assessment = {}
        for stage, roles in {"validation":("active","candidate"),"test_a":("previous","candidate","active"),
                             "test_b":("active","candidate","previous")}.items():
            pair = assessment[stage] = {}
            for role in roles:
                checkpoint = directory / (role+".json")
                label = stage+"_"+role
                summary,_ = order(rig,directory,label,seeds[stage],44,checkpoint,recipes_fn=all_recipes)
                pair[role] = check_order(directory/label,summary,seeds[stage],checkpoint,all_recipes,44)
                for line in (directory/label/"results.jsonl").read_text().splitlines():
                    r = json.loads(line)
                    if r["expected"] != STOCK_44[r["name"]][0]:
                        raise ValueError("Reference bin mismatch")
        if (sha(incumbent)!=active_sha or sha(parent_file)!=parent_sha or sha(directory/"previous.json")!=parent_sha
                or sha(directory/"candidate.json")!=candidate_sha or sha(directory/"active.json")!=active_sha
                or any(sha(Path(__file__).with_name(n))!=h for n,h in sources.items())
                or any(sha(runs / rel / name)!=digest for rel, values in evidence.items() for name,digest in values.items())):
            raise RuntimeError("Frozen inputs changed before completion")
        gates = {stage:gate(group) for stage,group in assessment.items()}
        for stage in ("test_a","test_b"):
            group=assessment[stage]
            gates[stage]["previous_no_regression"]=all(
                group["candidate"]["summary"][k]>=group["previous"]["summary"][k] for k in ("correct","strict"))
        passed=all(all(g.values()) for g in gates.values())
        metrics={role: rates([assessment[s][role] for s in ("test_a","test_b")])
                 for role in ("active","previous","candidate")}
        write(directory/"assessments.json",assessment)
        if passed:
            pending=models/"current.pending.json"
            shutil.copyfile(directory/"candidate.json",pending)
            pending.replace(models/"current.json")
        write(directory/"summary.json",dict(completed_utc=utc(),test_metrics=metrics,physical_orders=8,attempts=352,
              gates=gates,promoted=passed,candidate_sha256=candidate_sha,previous_sha256=parent_sha,
              active_sha256=sha(incumbent)))
        print("HEIGHT COMPLETE", gates, "promoted",passed,flush=True)
        status=0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run",type=Path,required=True,help="Completed conveyor_continuation run with three camera feeds.")
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    if args.seed is not None and args.seed<0:
        parser.error("Seed must be nonnegative.")
    root,default=setup_paths()
    with exclusive(root/"conveyor_models"):
        train(root,default,root/"conveyor_models",args.source_run,secrets.randbits(48) if args.seed is None else args.seed)
