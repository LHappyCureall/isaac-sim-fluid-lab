"""Acquire six fresh full-catalog conveyor feeds with matched optical contour measurements."""
from datetime import datetime
import json
from pathlib import Path
import secrets
import shutil
import traceback

from conveyor_general_training import SOURCES, check_order, utc
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import setup_paths
from train_conveyor_shape_vision import all_recipes, check_labels
from train_conveyor_sorting import order


PARENT = "conveyor_general_vision_20261203_192338_037326"
PARENT_SHA = "9a865bf428ef5e87f414568bdba2fb018e3ed33b53f8bd2ba00b89f673156528"
STAGES = ("train_a", "train_b", "train_c", "train_d", "camera_a", "camera_b")


def fresh_seeds(runs, stages):
    used = set()
    for manifest in runs.glob("conveyor_*/protocol.json"):
        seeds = json.loads(manifest.read_bytes()).get("seeds", {})
        used.update(seeds.values() if isinstance(seeds, dict) else seeds)
    for manifest in runs.glob("conveyor_*/summary.json"):
        used.add(json.loads(manifest.read_bytes()).get("seed"))
    while True:
        seed = secrets.randbits(48)
        proposed = {label: seed + i for i, label in enumerate(stages)}
        if not used.intersection(proposed.values()):
            return proposed


def capture():
    runs, _ = setup_paths()
    model = runs / PARENT / "candidate.json"
    if sha(model) != PARENT_SHA:
        raise ValueError("Historical short-return model changed")
    with exclusive(runs / "conveyor_models"):
        directory = runs / ("conveyor_outlines_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        directory.mkdir()
        seeds = fresh_seeds(runs, STAGES)
        names = (*SOURCES, "conveyor_outline_features.py", "train_conveyor_shape_vision.py", Path(__file__).name)
        snapshot = directory / "source_snapshot"
        snapshot.mkdir()
        for name in names:
            shutil.copyfile(Path(__file__).with_name(name), snapshot/name)
        hashes = {name: sha(snapshot/name) for name in names}
        write(directory/"protocol.json", dict(stages=STAGES, seeds=seeds, sources=hashes,
              budget=264, created_utc=utc(), model_sha256=PARENT_SHA,
              split="Four 44-piece training feeds, two disjoint 44-piece camera calibration feeds. No task test orders."))
        print("OUTLINE COLLECTION",directory,flush=True)
        from isaacsim import SimulationApp
        app = SimulationApp({"headless":True,"renderer":"RayTracedLighting","extra_args":[
              "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
              "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        status = 1
        try:
            from conveyor_general_stock import EXTRA_STOCK
            from conveyor_sorting_scene import ConveyorRig
            rig = ConveyorRig(app,False,extra_parts=EXTRA_STOCK)
            logs = {}
            for stage in STAGES:
                result, labels = order(rig,directory,stage,seeds[stage],44,model,collect=True,recipes_fn=all_recipes)
                check_order(directory/stage,result,seeds[stage],model,all_recipes,44)
                check_labels(labels,directory/stage)
                if any(len(row["shape_extra_v1"]) != 9 for row in labels):
                    raise ValueError("Missing real outline measurements")
                logs[stage] = dict(labels=len(labels),sha256=sha(directory/stage/"labels.jsonl"),
                                   confirmed_parts=result["pieces"])
            if (sha(model)!=PARENT_SHA or any(sha(Path(__file__).with_name(n))!=h for n,h in hashes.items())):
                raise RuntimeError("Collection source/model changed")
            write(directory/"summary.json",dict(completed_utc=utc(),complete=True,attempts=264,labels=logs))
            print("OUTLINE COMPLETE",logs,flush=True)
            status=0
        except Exception:
            traceback.print_exc()
        finally:
            app.close(exit_code=status)


if __name__ == "__main__":
    capture()
