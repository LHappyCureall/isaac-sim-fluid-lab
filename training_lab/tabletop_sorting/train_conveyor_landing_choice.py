"""Calibrate lateral landing selection in PhysX with the brisk return and throw held fixed."""

import json
import os
import shutil
import traceback
from datetime import datetime
from pathlib import Path

from collect_conveyor_outlines import fresh_seeds
from conveyor_general_training import SOURCES, check_order, clear, rates, utc
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import default_model, setup_paths
from train_conveyor_shape_vision import STOCK_44, all_recipes
from train_conveyor_sorting import order


HERE = Path(__file__).resolve().parent
PARENT = "conveyor_fast_landing_20261203_233816_415338/candidate.json"
PARENT_HASH = "584057cbae1957cd42b3715d4f35761d88883403915bac9d2d96c7ef6d20b854"
DEV = ("dev_a", "dev_b")
EVAL = ("val", "test_a", "test_b")
N = len(STOCK_44)


def freeze_sources(workspace, directory):
    names = (*SOURCES, "clutter_counts.py", "clutter_experience.py", "collect_conveyor_outlines.py",
             "conveyor_outline_features.py", "conveyor_refined_vision.py", "conveyor_shape_classifier.py",
             "conveyor_round_training.py", "conveyor_box_landing.py", "train_conveyor_shape_vision.py",
             "conveyor_landing_choice.py", Path(__file__).name)
    files = [HERE / name for name in names]
    files.extend(workspace / sub for sub in ("projects/franka_cup_cell/cup_scene.py",
                 "projects/franka_air_hockey/panda_ik.py", "training_lab/cup_handling/vision_training/vision.py"))
    snapshot = directory / "source_snapshot"
    snapshot.mkdir()
    hashes = {}
    for path in files:
        shutil.copyfile(path, snapshot / path.name)
        hashes[path.name] = sha(path)
    return files, hashes


def dev_rank(trials, role):
    rows = [trials[stage][role]["summary"] for stage in DEV]
    strict = sum(row["strict"] for row in rows)
    return (all(clear(row) for row in rows), strict, min(row["strict"] for row in rows),
            sum(row["correct"] for row in rows), strict / sum(row["physics_s"] for row in rows))


def train(runs, base):
    from conveyor_landing_choice import PROFILES, attach_bin_camera

    parent = runs / PARENT
    incumbent = default_model(runs, base)
    if sha(parent) != PARENT_HASH:
        raise ValueError("The brisk reference checkpoint differs from the calibrated parent")
    if len(PROFILES) != 2 or {"parent", "candidate"}.intersection(PROFILES):
        raise ValueError("This calibration expects two new landing selectors")
    directory = runs / ("conveyor_landing_choice_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    incumbent_hash = sha(incumbent)
    shutil.copyfile(parent, directory / "parent.json")
    original = json.loads(parent.read_bytes())
    if "conveyor_landing_choice" in original:
        raise ValueError("Parent already has an adaptive landing selector")
    for role, settings in PROFILES.items():
        write(directory / (role + ".json"), dict(original, conveyor_landing_choice=settings))
    paths, hashes = freeze_sources(HERE.parents[1], directory)
    seeds = fresh_seeds(runs, (*DEV, *EVAL))
    roles = ("parent", *PROFILES)
    calibration_labels = {f"development_{suffix}_brisk/results.jsonl": sha(
        parent.parent / f"development_{suffix}_brisk" / "results.jsonl") for suffix in ("a", "b")}
    schedule = {"dev_a": roles, "dev_b": tuple(reversed(roles)), "val": ("parent", "candidate"),
                "test_a": ("candidate", "parent"), "test_b": ("parent", "candidate")}
    write(directory / "protocol.json", dict(created_utc=utc(), pid=os.getpid(), seeds=seeds,
          sources=hashes, parent_file=PARENT, parent_sha256=PARENT_HASH, active_sha256=incumbent_hash,
          prior_development_label_hashes=calibration_labels,
          active_file=os.path.relpath(incumbent, runs), profiles=PROFILES, schedule=schedule,
          pieces_per_order=N, physical_orders=12, physical_attempts=12*N,
          selection="Choose between the two selectors on dev_a and dev_b only. Rank by all clear, total strict, "
                    "worst-order strict, total retained correct and strict/simulation second. Ties use declared order.",
          comparison="Both roles render the bin camera. Only the selector may change horizontal aim. "
                     "Count all pieces, including camera and grasp failures. Wall time includes sensor processing.",
          acceptance="Each of val, test_a and test_b must be all strict and clear. Strict count must improve "
                     "over the paired parent in the two tests combined. The combined test physics time must be "
                     "shorter to claim reduced process duration. Effective throughput is a separate outcome.",
          deployment="Research comparison against brisk. Playback uses its separately qualified incumbent."))
    print("LANDING RUN", directory, seeds, flush=True)
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "extra_args": [
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    status = 1
    try:
        from conveyor_general_stock import EXTRA_STOCK
        from conveyor_sorting_scene import ConveyorRig
        rig = ConveyorRig(app, False, extra_parts=EXTRA_STOCK)
        attach_bin_camera(rig)
        trials = {}
        for stage, stage_roles in schedule.items():
            if stage == "val":
                ranks = {role: dev_rank(trials, role) for role in roles}
                selected = max(PROFILES, key=ranks.get)
                candidate = directory / "candidate.json"
                shutil.copyfile(directory / (selected + ".json"), candidate)
                candidate_hash = sha(candidate)
                write(directory / "freeze.json", dict(frozen_utc=utc(), selected=selected,
                      candidate_sha256=candidate_hash, parent_sha256=PARENT_HASH, development_ranks=ranks))
                print("LANDING FROZEN", selected, candidate_hash, flush=True)
            trials[stage] = {}
            for role in stage_roles:
                checkpoint = directory / (role + ".json")
                name = f"{stage}_{role}"
                print("LANDING ORDER", name, flush=True)
                summary, _ = order(rig, directory, name, seeds[stage], N, checkpoint, recipes_fn=all_recipes)
                trials[stage][role] = check_order(directory / name, summary, seeds[stage], checkpoint, all_recipes, N)
                picks = [json.loads(line) for line in (directory / name / "picks.jsonl").read_bytes().splitlines()]
                if not any((row.get("landing_selection") or {}).get("visible") for row in picks):
                    raise RuntimeError(f"No usable bin depth measurements in {name}")
                print("LANDING SCORED", name, summary["strict"], summary["correct"], summary["physics_s"], flush=True)
        if any(sha(path) != hashes[path.name] or sha(directory / "source_snapshot" / path.name) != hashes[path.name]
               for path in paths):
            raise RuntimeError("Training source changed during this run")
        if (sha(parent) != PARENT_HASH or sha(directory / "parent.json") != PARENT_HASH
                or sha(default_model(runs, base)) != incumbent_hash or sha(candidate) != candidate_hash):
            raise RuntimeError("Frozen or playback checkpoint changed")
        groups = {role: rates([trials[stage][role] for stage in EVAL[1:]]) for role in ("candidate", "parent")}
        new, old = groups["candidate"], groups["parent"]
        gates = {"every_eval_order_strict_and_clear": all(trials[s]["candidate"]["summary"]["strict"] == N
                 and clear(trials[s]["candidate"]["summary"]) for s in EVAL),
                 "test_strict_count_improved": new["strict"] > old["strict"],
                 "test_process_shorter": old["physics_s"] - new["physics_s"] >= .005}
        write(directory / "assessments.json", trials)
        write(directory / "summary.json", dict(complete=True, completed_utc=utc(), attempts=12*N,
              selected=selected, candidate_sha256=candidate_hash, parent_sha256=PARENT_HASH,
              test_metrics=groups, gates=gates, goals_met=all(gates.values()), promoted=False))
        print("LANDING COMPLETE", gates, flush=True)
        status = 0
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
        write(directory / "failure.json", dict(utc=utc(), traceback=error))
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    root, base_model = setup_paths()
    with exclusive(root / "conveyor_models"):
        train(root, base_model)
