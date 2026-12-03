"""Continue a frozen conveyor RGB-D candidate on fresh orders; evaluate against both baselines."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import secrets
import shutil
import traceback

import numpy as np

from conveyor_general_training import SOURCES, check_order, gate, rates, utc
from conveyor_shape_classifier import fit_calibrated
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import default_model, setup_paths
from train_conveyor_shape_vision import STOCK_44, all_recipes, check_labels
from train_conveyor_sorting import order


PRIOR = "conveyor_general_vision_20261203_192338_037326"
STAGES = ("train_a", "train_b", "camera_validation", "bin_development", "validation", "test_a", "test_b")
ANGULAR = sorted(name for name, spec in STOCK_44.items() if spec[0] == "box")


def angular_recipes(seed, count):
    if count != len(ANGULAR):
        raise ValueError("The landing calibration needs each angular part exactly once.")
    random = np.random.default_rng(seed)
    for seq, name in enumerate(random.permutation(ANGULAR), 1):
        yield seq, (str(name), float(random.uniform(-np.pi, np.pi)), float(random.uniform(-.016, .016)),
                    int(random.integers(6)), float(random.uniform(.013, .032)))


def camera_rank(score):
    return (score["correct"], min(group["correct"] / group["total"] for group in score["groups"].values()),
            -score["height_mae_mm"])


def candidate_for(previous, vision, spread):
    delivery = previous["conveyor_delivery"].copy()
    if spread:
        # Wider landing lanes and a 6 mm earlier release for visually thick angular parts.
        delivery.update(thick_box_release_y_m=.034, lane_scale=1.10)
    return {**previous, "vision": vision, "conveyor_delivery": delivery}


def train(rig, runs, base, models, previous_run, seed):
    incumbent = default_model(runs, base)
    previous_file = previous_run / "candidate.json"
    previous_sha = sha(previous_file)
    record = json.loads((previous_run / "summary.json").read_bytes())
    if previous_sha != record["candidate_sha256"] or previous_sha != json.loads(
            (previous_run / "freeze.json").read_bytes())["candidate_sha256"]:
        raise ValueError("The parent checkpoint differs from its completed run.")
    previous = json.loads(previous_file.read_bytes())
    seeds = {stage: seed + index for index, stage in enumerate(STAGES)}
    used = set()
    for manifest in runs.glob("conveyor_*/protocol.json"):
        past = json.loads(manifest.read_bytes()).get("seeds", {})
        used.update(past.values() if isinstance(past, dict) else past)
    for summary in runs.glob("conveyor_*/summary.json"):
        used.add(json.loads(summary.read_bytes()).get("seed"))
    if used.intersection(seeds.values()):
        raise ValueError("Previously used supply seed; choose a fresh seed.")
    directory = runs / ("conveyor_continuation_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    source_dir = Path(__file__).parent
    sources = {name: sha(source_dir / name) for name in (
        *SOURCES, "conveyor_shape_classifier.py", "train_conveyor_shape_vision.py", Path(__file__).name)}
    active_sha = sha(incumbent)
    shutil.copyfile(incumbent, directory / "active.json")
    shutil.copyfile(previous_file, directory / "previous.json")
    write(directory / "protocol.json", dict(created_utc=utc(), seeds=seeds, sources=sources,
          skus=sorted(STOCK_44), physical_orders=13, physical_attempts=528, active_sha256=active_sha,
          parent_run=previous_run.name, previous_sha256=previous_sha,
          training="88 fresh RGB-D labels, options include frozen parent bank. One separate 44-piece camera calibration.",
          bin_development="Two physical 22-piece angular orders with identical feed. Keep or widen landing lanes and release 6 mm earlier for thick angular objects. Rank by final strict, correct, wrong, then throughput.",
          evaluation="One validation pair against the default. Two independent 44-piece orders each run with default, frozen parent candidate and new candidate. Never fit on these three seeds.",
          promotion="Every candidate piece strict, clear and >=3% faster than default on every validation/test order. On each test also require no strict or final correct regressions against the previous candidate."))
    print("CONTINUATION RUN", directory, flush=True)
    assessments = {}

    def execute(split, role, collect=False):
        path = directory / (role + ".json")
        folder = split + "_" + role
        angular = split == "bin_development"
        count = len(ANGULAR) if angular else len(STOCK_44)
        recipes = angular_recipes if angular else all_recipes
        summary, labels = order(rig, directory, folder, seeds[split], count, path, collect=collect, recipes_fn=recipes)
        checked = check_order(directory / folder, summary, seeds[split], path, recipes, count)
        if any(row["expected"] != STOCK_44[row["name"]][0] for row in (
                json.loads(line) for line in (directory / folder / "results.jsonl").read_text().splitlines())):
            raise RuntimeError("Reference bin differs from the declared catalog")
        assessments.setdefault(split, {})[role] = checked
        if collect:
            check_labels(labels, directory / folder)
        return labels

    labels = execute("train_a", "previous", True) + execute("train_b", "previous", True)
    calibration = execute("camera_validation", "previous", True)
    vision, diagnostics = fit_calibrated(previous["vision"], labels, calibration)
    keep_parent = camera_rank(diagnostics["incumbent"]) > camera_rank(diagnostics["candidate"])
    if keep_parent:
        vision = previous["vision"]
    write(directory / "camera_selection.json", dict(diagnostics=diagnostics, used_parent=keep_parent,
          training_labels=len(labels), calibration_labels=len(calibration),
          label_sha256={stage: sha(directory / (stage + "_previous") / "labels.jsonl") for stage in STAGES[:3]}))
    for role in ("original_lanes", "spread_lanes"):
        write(directory / (role + ".json"), candidate_for(previous, vision, role == "spread_lanes"))
        execute("bin_development", role)

    def landing_rank(role):
        s = assessments["bin_development"][role]["summary"]
        return s["strict"], s["correct"], -s["wrong"], s["correct"] / s["physics_s"]

    selected = max(("original_lanes", "spread_lanes"), key=landing_rank)
    candidate = directory / "candidate.json"
    shutil.copyfile(directory / (selected + ".json"), candidate)
    frozen = sha(candidate)
    write(directory / "freeze.json", dict(frozen_utc=utc(), candidate_sha256=frozen,
          active_sha256=active_sha, previous_sha256=previous_sha, selected=selected, used_parent_vision=keep_parent,
          camera_sha256=sha(directory / "camera_selection.json"),
          landing={r: a["summary"] for r, a in assessments["bin_development"].items()}))
    print("FROZEN", selected, frozen, flush=True)
    schedule = {"validation": ("active", "candidate"), "test_a": ("candidate", "previous", "active"),
                "test_b": ("active", "previous", "candidate")}
    for split, roles in schedule.items():
        for role in roles:
            execute(split, role)
    if (sha(candidate) != frozen or sha(incumbent) != active_sha or sha(directory / "active.json") != active_sha
            or sha(previous_file) != previous_sha or sha(directory / "previous.json") != previous_sha
            or any(sha(source_dir / name) != digest for name, digest in sources.items())):
        raise RuntimeError("A frozen input changed.")
    gates = {stage: gate(assessments[stage]) for stage in schedule}
    for stage in ("test_a", "test_b"):
        new = assessments[stage]["candidate"]["summary"]
        old = assessments[stage]["previous"]["summary"]
        gates[stage]["previous_no_regression"] = all(new[k] >= old[k] for k in ("strict", "correct"))
    passed = all(all(flags.values()) for flags in gates.values())
    metrics = {role: rates([assessments[stage][role] for stage in ("test_a", "test_b")])
               for role in ("active", "previous", "candidate")}
    write(directory / "assessments.json", assessments)
    if passed:
        pending = models / "current.pending.json"
        shutil.copyfile(candidate, pending)
        pending.replace(models / "current.json")
    write(directory / "summary.json", dict(completed_utc=utc(), attempts=528, physical_orders=13,
          test_metrics=metrics, gates=gates, promoted=passed, selected=selected, candidate_sha256=frozen,
          previous_sha256=previous_sha, parent_sha256=active_sha, active_sha256=sha(incumbent)))
    print("CONTINUATION COMPLETE", directory, gates, "promoted", passed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-run", type=Path, help="Completed vision candidate run (verified by SHA).")
    parser.add_argument("--seed", type=int, help="Start of seven fresh consecutive order seeds.")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("Seeds must be nonnegative.")
    runs, base = setup_paths()
    models = runs / "conveyor_models"
    with exclusive(models):
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "extra_args": [
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        status = 1
        try:
            from conveyor_general_stock import EXTRA_STOCK
            from conveyor_sorting_scene import ConveyorRig
            rig = ConveyorRig(app, False, extra_parts=EXTRA_STOCK)
            train(rig, runs, base, models, args.previous_run or runs / PRIOR,
                  secrets.randbits(48) if args.seed is None else args.seed)
            status = 0
        except Exception:
            traceback.print_exc()
        finally:
            app.close(exit_code=status)


if __name__ == "__main__":
    main()
