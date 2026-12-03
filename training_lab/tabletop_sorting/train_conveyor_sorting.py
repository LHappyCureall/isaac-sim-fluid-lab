"""Train the conveyor RGB-D classifier and compare it with the current policy in PhysX."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import secrets
import shutil
import traceback
from types import SimpleNamespace

from incremental_sorting import classifier, exclusive, sha, write
from run_conveyor_sorting import default_model, run, setup_paths


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def order(rig, directory, name, seed, count, checkpoint, collect=False, *, focused=False, recipes_fn=None):
    destination = directory / name
    destination.mkdir()
    rig.begin_order()
    args = SimpleNamespace(count=count, seed=seed, model_sha=sha(checkpoint),
                           snapshot=False, collect_labels=collect, focused=focused, recipes_fn=recipes_fn)
    run(rig, args, destination, read(checkpoint))
    result = read(destination / "summary.json")
    if result["pieces"] != count:
        raise RuntimeError(f"Incomplete {name} order")
    labels = []
    if collect and (destination / "labels.jsonl").is_file():
        labels = [json.loads(line) for line in (destination / "labels.jsonl").read_text().splitlines()]
    if collect and len(labels) * 2 < count:
        raise RuntimeError(f"Too few verified station labels in {name}: {len(labels)}/{count}")
    return result, labels


def improves(candidate, baseline):
    if not all(r["finished"] and r["admitted"] == r["requested"] for r in (candidate,baseline)):
        raise ValueError("Incomplete supply in conveyor comparison")
    if (candidate["pieces"], candidate["seed"]) != (baseline["pieces"], baseline["seed"]):
        raise ValueError("Unpaired conveyor orders")
    if candidate["supply_sha256"] != baseline["supply_sha256"]:
        print("Different physical stock supplied; this comparison cannot promote a model.", flush=True)
        return False
    return (candidate["strict"] >= baseline["strict"] and candidate["correct"] >= baseline["correct"]
            and candidate["wrong"] <= baseline["wrong"] and candidate["multi_lifts"] <= baseline["multi_lifts"]
            and (candidate["strict"] > baseline["strict"] or candidate["correct"] > baseline["correct"]))


def train(rig, runs, models, base, count, seed):
    incumbent = default_model(runs, base)
    past_seeds = set()
    history = []
    for manifest in sorted(runs.glob("conveyor_train_*/protocol.json")):
        past_seeds.update(read(manifest)["seeds"].values())
        collection = manifest.parent / "training_labels.json"
        if collection.is_file():
            history.extend(read(collection))
    for pattern in ("conveyor_efficiency_*/protocol.json","conveyor_return_*/protocol.json","conveyor_round_*/protocol.json","conveyor_general_*/protocol.json"):
        for manifest in runs.glob(pattern):
            past_seeds.update(read(manifest)["seeds"].values())
    roles = ("train_a", "train_b", "camera_validation", "validation", "test")
    seeds = {role: seed + offset for offset, role in enumerate(roles)}
    if past_seeds.intersection(seeds.values()):
        raise ValueError("These seeds were used in a prior round. Omit --seed for new orders.")
    directory = runs / ("conveyor_train_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    baseline = directory / "baseline.json"
    shutil.copyfile(incumbent, baseline)
    write(directory / "protocol.json", dict(seeds=seeds, count_per_order=count, feed_mode="rolling",
          baseline_sha256=sha(baseline), history_labels=len(history),
          gate="Improve correct or strict on both paired orders; no loss in either or more wrong bins or multiple lifts."))
    print("TRAINING ROUND", directory, seeds, flush=True)
    new = []
    for role in ("train_a", "train_b"):
        _, labels = order(rig, directory, role, seeds[role], count, baseline, True)
        new.extend(labels)
    write(directory / "training_labels.json", new)
    _, validation_labels = order(rig, directory, "camera_validation", seeds["camera_validation"], count, baseline, True)
    parent = read(baseline)
    vision, camera = classifier(history + new, parent, validation_labels)
    candidate = directory / "candidate.json"
    write(candidate, dict(parent, vision=vision))
    frozen = sha(candidate)
    write(directory / "freeze.json", dict(candidate_sha256=frozen, camera=camera))
    paired = {}
    passed = {}
    for split, sequence in (("validation", ("baseline","candidate")), ("test", ("candidate","baseline"))):
        paired[split] = {}
        for role in sequence:
            checkpoint = baseline if role == "baseline" else candidate
            paired[split][role], _ = order(rig, directory, f"{split}_{role}", seeds[split], count, checkpoint)
        passed[split] = improves(paired[split]["candidate"], paired[split]["baseline"])
    if sha(candidate) != frozen or sha(default_model(runs,base)) != sha(baseline):
        raise RuntimeError("A comparison model changed during the round")
    promote = all(passed.values())
    if promote:
        pending = models / "current.tmp"
        shutil.copyfile(candidate, pending)
        pending.replace(models / "current.json")
    summary = dict(new_training_labels=len(new), historical_training_labels=len(history),
                   camera_validation=camera, paired=paired, improved=passed, promoted=promote,
                   candidate_sha256=frozen, active_sha256=sha(default_model(runs,base)))
    write(directory / "summary.json", summary)
    print("FINISHED", directory, "promoted", promote, "paired gates", passed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, help="Stream length (default 16; full-catalog fixtures have 36)")
    parser.add_argument("--seed", type=int, help="First of five new order seeds")
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--general-shapes", action="store_true",
                        help="Calibrate motion on the full catalog and test four new shape families (304 physical picks)")
    tuning.add_argument("--round-items", action="store_true",
                        help="Train thin-round grasp and tall-round toss with the short return (--count sets the mixed test length)")
    tuning.add_argument("--return-path", action="store_true",
                        help="Calibrate standby near the next pick; keep perception, grasp and release fixed")
    tuning.add_argument("--efficiency", action="store_true",
                        help="Calibrate pickup and release, then compare conveyor speed and success")
    args = parser.parse_args()
    if args.general_shapes and args.count not in (None, 36):
        parser.error("--general-shapes uses all 36 catalog variants per full order")
    if args.count is None:
        args.count = 36 if args.general_shapes else 16
    if args.count < 1 or (args.seed is not None and args.seed < 0):
        parser.error("count must be positive; seed must be non-negative")
    runs, base = setup_paths()
    models = runs / "conveyor_models"
    models.mkdir(parents=True, exist_ok=True)
    with exclusive(models):
        from isaacsim import SimulationApp
        app = SimulationApp({"headless":True, "renderer":"RayTracedLighting", "extra_args":[
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        status = 1
        try:
            from conveyor_sorting_scene import ConveyorRig
            extra_parts = ()
            if args.general_shapes:
                from conveyor_general_stock import EXTRA_STOCK
                extra_parts = EXTRA_STOCK
            rig = ConveyorRig(app, False, extra_parts=extra_parts)
            seed = args.seed if args.seed is not None else secrets.randbits(48)
            if args.general_shapes:
                from conveyor_general_training import train_general
                train_general(rig, runs, models, base, seed, order)
            elif args.round_items:
                from conveyor_round_training import train_round_items
                train_round_items(rig,runs,models,base,args.count,seed,order)
            elif args.efficiency or args.return_path:
                from conveyor_efficiency import calibrate
                calibrate(rig, runs, models, base, args.count, seed, order, return_only=args.return_path)
            else:
                train(rig, runs, models, base, args.count, seed)
            status = 0
        except Exception:
            traceback.print_exc()
        finally:
            app.close(exit_code=status)


if __name__ == "__main__":
    main()
