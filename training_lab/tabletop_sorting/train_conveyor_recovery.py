"""Replay two sorting failures, then compare accuracy and overlapping observation on fresh orders."""
import json
import os
import shutil
import traceback
from datetime import datetime
from pathlib import Path

from collect_conveyor_outlines import fresh_seeds
from conveyor_barrel_refinement import build_profile
from conveyor_early_scan import PROFILE as EARLY_SCAN
from conveyor_general_training import check_order, clear, gate, utc
from conveyor_landing_choice import attach_bin_camera
from conveyor_landing_guard import PROFILE as LANDING_GUARD
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import default_model, setup_paths
from train_conveyor_landing_choice import freeze_sources
from train_conveyor_shape_vision import all_recipes
from train_conveyor_sorting import order


HERE = Path(__file__).resolve().parent
PARENT_RUN = "conveyor_landing_choice_20261204_142622_176553"
PARENT_SHA = "d288f607b8d2252bcf7594dc4caf17d38fbcb5781ad37c8a3f32c5a890a41914"
SCHEDULE = {"replay_a": ("parent", "accuracy"), "replay_b": ("parent", "accuracy"),
            "val": ("active", "parent", "accuracy", "fast"),
            "test_a": ("fast", "accuracy", "parent", "active"),
            "test_b": ("parent", "active", "fast", "accuracy")}


def train(runs, base):
    previous = runs / PARENT_RUN
    parent = previous / "candidate.json"
    if sha(parent) != PARENT_SHA:
        raise ValueError("Original landing selector checkpoint changed")
    protocol = json.loads((previous / "protocol.json").read_bytes())
    seeds = fresh_seeds(runs, ("val", "test_a", "test_b"))
    seeds.update(replay_a=protocol["seeds"]["test_a"], replay_b=protocol["seeds"]["test_b"])
    run = runs / ("conveyor_recovery_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir()
    active = default_model(runs, base)
    shutil.copyfile(active, run / "active.json")
    shutil.copyfile(parent, run / "parent.json")
    data = json.loads(parent.read_bytes())
    accuracy = dict(data, conveyor_barrel_refinement=build_profile(runs, data), conveyor_landing_guard=LANDING_GUARD)
    write(run / "accuracy.json", accuracy)
    write(run / "fast.json", dict(accuracy, conveyor_early_scan=EARLY_SCAN))
    models = {r:sha(run / f"{r}.json") for r in SCHEDULE["val"]}
    sources, hashes = freeze_sources(HERE.parents[1], run)
    for name in ("conveyor_barrel_refinement.py", "conveyor_landing_guard.py", "conveyor_early_scan.py", Path(__file__).name):
        source = HERE / name
        shutil.copyfile(source, run / "source_snapshot" / name)
        sources.append(source)
        hashes[name] = sha(source)
    write(run / "protocol.json", dict(created_utc=utc(), pid=os.getpid(), seeds=seeds, schedule=SCHEDULE,
          sources=hashes, model_sha256=models, parent_run=PARENT_RUN, active_file=os.path.relpath(active, runs),
          attempts=704, pieces_per_order=44,
          selection="Freeze both options before replay. Choose on validation only, first clear motion, then strict, correct, shortest physics time.",
          gate="Selected role must be all 44 strict and clear, >=3% faster in correct/sim min than active, no slower than parent, on each validation and test order. Promote after independent audit only."))
    print("RECOVERY RUN", run, seeds, flush=True)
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
        results = {}
        for stage, roles in SCHEDULE.items():
            results[stage] = {}
            for role in roles:
                name = f"{stage}_{role}"
                checkpoint = run / f"{role}.json"
                print("RECOVERY ORDER", name, flush=True)
                summary, _ = order(rig, run, name, seeds[stage], 44, checkpoint, recipes_fn=all_recipes)
                checked = check_order(run / name, summary, seeds[stage], checkpoint, all_recipes, 44)
                results[stage][role] = checked["summary"]
                print("RECOVERY SCORED", name, summary["strict"], summary["physics_s"], flush=True)
            if stage == "val":
                def rank(role):
                    r = results["val"][role]
                    return clear(r), r["strict"], r["correct"], -r["physics_s"]
                selected = max(("accuracy", "fast"), key=rank)
                write(run / "freeze.json", dict(frozen_utc=utc(), selected=selected, candidate_sha256=models[selected],
                      model_sha256=models, ranks={r:rank(r) for r in ("accuracy", "fast")}))
        if any(sha(path) != hashes[path.name] or sha(run / "source_snapshot" / path.name) != hashes[path.name] for path in sources):
            raise ValueError("Source changed during run")
        if (sha(parent) != PARENT_SHA or sha(active) != models["active"]
                or any(sha(run / f"{role}.json") != h for role,h in models.items())):
            raise ValueError("A frozen checkpoint changed")
        gates = {}
        for stage in ("val", "test_a", "test_b"):
            s = results[stage]
            g = gate({"candidate":{"summary":s[selected]}, "active":{"summary":s["active"]}})
            g["no_slower_than_parent"] = s[selected]["physics_s"] <= s["parent"]["physics_s"]
            gates[stage] = g
        write(run / "summary.json", dict(complete=True, completed_utc=utc(), attempts=704, selected=selected,
              gates=gates, eligible=all(all(v.values()) for v in gates.values()), results=results))
        print("RECOVERY COMPLETE", selected, gates, flush=True)
        status = 0
    except Exception:
        problem = traceback.format_exc()
        print(problem, flush=True)
        write(run / "failure.json", dict(utc=utc(), traceback=problem))
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    root, base_model = setup_paths()
    with exclusive(root / "conveyor_models"):
        train(root, base_model)
