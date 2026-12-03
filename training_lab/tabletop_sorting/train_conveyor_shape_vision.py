"""Collect real conveyor RGB-D labels, fit a classifier, and compare paired physical orders."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import secrets
import shutil
import traceback

from clutter_stock import STOCK
from conveyor_general_stock import EXTRA_STOCK, _balanced_recipes
from conveyor_general_training import SOURCES, check_order, gate, rates, utc
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import default_model, setup_paths
from train_conveyor_sorting import order

STOCK_44 = {**STOCK, **EXTRA_STOCK}
COUNT = 44
ACTION_RUN = "conveyor_general_20261203_185353_619879"
ACTION_SHA = "f8718037d9842c9acbda944c46baac3f01acf0f454568342714ae27e3a5f98d6"
PHASES = ("train_a", "train_b", "camera_validation", "validation", "test_a", "test_b")


def all_recipes(seed, count):
    yield from _balanced_recipes(STOCK_44, seed, count)


def check_labels(labels, folder):
    """Check each admitted label against its own completed pickup, allowing absent ambiguous labels."""
    picks = {r["piece"]: r for r in (json.loads(line) for line in (folder / "picks.jsonl").read_text().splitlines())}
    seen = set()
    for label in labels:
        piece = label["piece"]
        if (piece in seen or piece not in picks or picks[piece]["name"] != label["name"]
                or label["name"] not in STOCK_44 or not 0 <= label["match_m"] <= .010
                or len(label["shape"]) != 7 or not all(math.isfinite(x) for x in label["shape"])):
            raise ValueError(f"Invalid visual label for {label['name']} at pick {piece} in {folder}")
        seen.add(piece)


def train(rig, runs, models, base, seed, motion_run=None):
    from conveyor_shape_classifier import fit_calibrated

    seeds = dict(zip(PHASES, range(seed, seed + len(PHASES)), strict=True))
    for manifest in runs.glob("conveyor_*/protocol.json"):
        previous = json.loads(manifest.read_bytes()).get("seeds", {})
        prior = previous.values() if isinstance(previous, dict) else previous
        if set(prior).intersection(seeds.values()):
            raise ValueError(f"Seed already used by {manifest.parent.name}. Omit --seed to generate fresh orders.")
    for previous_summary in runs.glob("conveyor_*/summary.json"):
        previous_seed = json.loads(previous_summary.read_bytes()).get("seed")
        if previous_seed in seeds.values():
            raise ValueError(f"Seed already used by {previous_summary.parent.name}.")

    original = Path(motion_run) if motion_run is not None else runs / ACTION_RUN
    motion_file = original / "candidate.json"
    freeze = json.loads((original / "freeze.json").read_bytes())
    if (freeze["selected"] != "earlier" or freeze["candidate_sha256"] != ACTION_SHA
            or sha(motion_file) != ACTION_SHA):
        raise RuntimeError("The original frozen general-shape motion checkpoint is missing or differs")
    motion = json.loads(motion_file.read_bytes())
    motion_settings = {key: motion[key] for key in ("conveyor_return", "conveyor_delivery")}
    directory = runs / ("conveyor_general_vision_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    checkpoints = {role: directory / f"{role}.json" for role in ("active", "candidate")}
    shutil.copyfile(default_model(runs, base), checkpoints["active"])
    active_sha = sha(checkpoints["active"])
    active = json.loads(checkpoints["active"].read_bytes())
    sources = {name: sha(Path(__file__).with_name(name)) for name in (
        *SOURCES, "train_conveyor_shape_vision.py", "conveyor_shape_classifier.py")}
    write(directory / "protocol.json", dict(
        created_utc=utc(), seeds=seeds, skus=sorted(STOCK_44), pieces_per_order=COUNT, physical_orders=9,
        physical_attempts=9*COUNT, sources=sources, active_sha256=active_sha, motion_run=original.name,
        motion_sha256=ACTION_SHA, motion_settings=motion_settings,
        stages="Train on 2 physical orders. Select camera hyperparameters on a separate physical order. Freeze. Independently compare the joint vision+motion candidate with the incumbent on one validation and two test orders.",
        coverage="All 44 catalog variants once per order; new poses, offsets, colors and masses. Four former transfer families are now supervised. These tests measure known shapes in new conditions.",
        gate="Every candidate piece strict on every paired order; zero wrong/multiple lifts/return contacts/camera fallbacks, observed all, idle error <=15 mm; correct/sim minute >=1.03 times incumbent per order.",
    ))
    print("SHAPE VISION ROUND", directory, flush=True)
    assessments = {}
    collections = {}

    def run_order(split, role, collect=False):
        folder = split + "_" + role
        checkpoint = checkpoints[role]
        result, labels = order(rig, directory, folder, seeds[split], COUNT, checkpoint,
                               collect=collect, recipes_fn=all_recipes)
        checked = check_order(directory / folder, result, seeds[split], checkpoint, all_recipes, COUNT)
        for line in (directory / folder / "results.jsonl").read_text().splitlines():
            item = json.loads(line)
            if item["expected"] != STOCK_44[item["name"]][0]:
                raise ValueError(f"Wrong reference bin for {item['name']} in {folder}")
            checked["by_sku"][item["name"]].update(
                predicted=item["predicted"], expected=item["expected"], final_bin=item["final_bin"],
                classified=item["predicted"] == item["expected"], single_lift=item["lifted_alone"])
        assessments.setdefault(split, {})[role] = checked
        if collect:
            check_labels(labels, directory / folder)
            collections[split] = labels

    for split in PHASES[:3]:
        run_order(split, "active", collect=True)
    examples = collections["train_a"] + collections["train_b"]
    calibration = collections["camera_validation"]
    train_coverage = Counter(r["name"] for r in examples)
    camera_coverage = Counter(r["name"] for r in calibration)
    write(directory / "label_coverage.json", dict(training=train_coverage, camera_validation=camera_coverage))
    missing = sorted(set(STOCK_44) - train_coverage.keys())
    if missing:
        raise ValueError("No verified training label for " + ", ".join(missing))
    vision, diagnostics = fit_calibrated(active["vision"], examples, calibration)
    write(checkpoints["candidate"], {**active, **motion_settings, "vision": vision})
    frozen = sha(checkpoints["candidate"])
    write(directory / "freeze.json", dict(frozen_utc=utc(), candidate_sha256=frozen, active_sha256=active_sha,
          motion_sha256=ACTION_SHA, training_labels=len(examples), calibration_labels=len(calibration),
          label_sha256={split: sha(directory / (split + "_active") / "labels.jsonl") for split in collections},
          camera=diagnostics))
    for i, split in enumerate(PHASES[3:]):
        for role in (("active", "candidate") if i%2 == 0 else ("candidate", "active")):
            run_order(split, role)
    if (sha(checkpoints["candidate"]) != frozen or sha(checkpoints["active"]) != active_sha
            or sha(default_model(runs, base)) != active_sha or sha(motion_file) != ACTION_SHA
            or any(sha(Path(__file__).with_name(name)) != digest for name, digest in sources.items())):
        raise RuntimeError("A frozen source or checkpoint changed during the comparison")
    gates = {split: gate(assessments[split]) for split in PHASES[3:]}
    passed = all(all(flags.values()) for flags in gates.values())
    metrics = {group: {r: rates([assessments[k][r] for k in cases]) for r in ("active", "candidate")}
               for group, cases in {"validation": ["validation"], "test": ["test_a", "test_b"]}.items()}
    write(directory / "assessments.json", assessments)
    if passed:
        pending = models / "current.tmp"
        shutil.copyfile(checkpoints["candidate"], pending)
        pending.replace(models / "current.json")
    write(directory / "summary.json", dict(completed_utc=utc(), physical_attempts=9*COUNT,
          promoted=passed, gates=gates, metrics=metrics, candidate_sha256=frozen, motion_sha256=ACTION_SHA,
          parent_sha256=active_sha, active_sha256=sha(default_model(runs,base))))
    print("SHAPE VISION COMPLETE", directory, gates, "promoted", passed, flush=True)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="First seed of six fresh full-catalog orders")
    parser.add_argument("--motion-run", type=Path, help="Relocated original general-shape run (verified by SHA)")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("Seed must be nonnegative")
    runs, base = setup_paths()
    models = runs / "conveyor_models"
    models.mkdir(parents=True, exist_ok=True)
    with exclusive(models):
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "extra_args": [
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        code = 1
        try:
            from conveyor_sorting_scene import ConveyorRig
            rig = ConveyorRig(app, False, extra_parts=EXTRA_STOCK)
            train(rig, runs, models, base, secrets.randbits(48) if args.seed is None else args.seed, args.motion_run)
            code = 0
        except Exception:
            traceback.print_exc()
        finally:
            app.close(exit_code=code)


if __name__ == "__main__":
    main()
