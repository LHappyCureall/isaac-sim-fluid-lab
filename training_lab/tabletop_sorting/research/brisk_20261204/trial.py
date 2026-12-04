"""One-shot calibration of high return travel and rectangular-bin landing on live PhysX."""
import argparse
import ast
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

HERE = Path(__file__).resolve().parent
PRIOR = "conveyor_refined_20261203_214033_682636"
TESTS = ("test_a", "test_b", "test_c")
EVAL = ("validation", *TESTS)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write("\n")


def local_sources(project, spec):
    """Collect static local imports without importing Kit or touching a camera."""
    root = project.parents[1]
    locations = (project, root / "projects/franka_cup_cell", root / "projects/franka_air_hockey",
                 root / "training_lab/cup_handling/vision_training")
    paths = {name: project / name for name in spec["sources"]}
    pending = list(paths.values())
    while pending:
        path = pending.pop()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            modules = [item.name for item in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                name = module.split(".")[0] + ".py"
                if name in paths:
                    continue
                match = next((loc / name for loc in locations if (loc / name).is_file()), None)
                if match is not None:
                    paths[name] = match
                    pending.append(match)
    return paths


def require(value, message):
    if not value:
        raise ValueError(message)


def safe_motion(s):
    t = s["travel"]
    return (s["multi_lifts"] == t["contact_picks"] == s["perception"]["camera_fallbacks"] == 0
            and t["observed"] == s["pieces"] and 0 <= t["max_idle_error_m"] <= .015)


def rank(summaries):
    return (all(safe_motion(s) for s in summaries), sum(s["strict"] for s in summaries),
            min(s["strict"] for s in summaries), sum(s["correct"] for s in summaries),
            sum(s["correct"] for s in summaries) / sum(s["physics_s"] for s in summaries))


def gate(group, ratio):
    a, b, c = [group[k]["summary"] for k in ("candidate", "active", "prior")]
    keys = ("supply_sha256", "seed", "pieces")
    require(all(a[k] == b[k] == c[k] for k in keys) and a["pieces"] == 44, "Unpaired evaluation")
    def rate(s):
        return s["correct"] / s["physics_s"]
    return {"all_strict": all(a[k] == 44 for k in ("strict","detected","classified","single_lifts","correct")),
            "clear": safe_motion(a) and a["wrong"] == 0,
            "fast_vs_prior": rate(a) >= ratio * rate(c), "fast_vs_active": rate(a) >= ratio * rate(b)}


def validate_inputs(project, runs, source, design):
    require(source.parent == runs and source.name.startswith("conveyor_refined_"), "Wrong source directory")
    spec, final, freeze = [read(source / name) for name in ("protocol.json", "summary.json", "freeze.json")]
    require(spec["collection"] == design["source_collection"] and final["complete"] and final["physical_orders"] == 18,
            "Current collection and completed standard protocol required")
    current = runs / "conveyor_models/current.json"
    prior = runs / PRIOR / "candidate.json"
    require(sha(source / "candidate.json") == final["candidate_sha256"] == freeze["candidate_sha256"],
            "Current standard candidate checkpoint mismatch")
    require(sha(prior) == design["last_refined_sha256"], "Prior checkpoint mismatch")
    require(sha(current) == sha(source / "active.json") == design["active_sha256"], "Current default changed")
    for name, expected in spec["sources"].items():
        require(sha(project / name) == sha(source / "source_snapshot" / name) == expected, "Changed source: " + name)
    for name, expected in spec["input_hashes"].items():
        require(sha(runs / name) == expected, "Changed input: " + name)
    return spec, final, current, prior


def needed(runs, source, final):
    if not final["eligible"]:
        return True
    companion = runs / source.name.replace("conveyor_refined_", "prior_refined_comparison_", 1) / "summary.json"
    if not companion.is_file():
        raise ValueError("Await the four paired prior-refined reference orders before deciding eligibility")
    result = read(companion)
    require(result["complete"] and result["additional_attempts"] == 176, "Historical-reference comparison incomplete")
    for stage in EVAL:
        actual = read(source / (stage + "_candidate") / "summary.json")
        x = result["orders"][stage]
        require(actual["seed"] == x["seed"] and actual["supply_sha256"] == x["feed_sha256"]
                and x["current"]["correct"] == actual["correct"] and x["current"]["physics_s"] == actual["physics_s"],
                "Mismatched prior-reference comparison: " + stage)
    return any(result["orders"][stage]["current"]["correct_per_sim_min"] <=
               result["orders"][stage]["prior_refined"]["correct_per_sim_min"] for stage in EVAL)


def launch(runs, project, source, design, spec, active, prior):
    from collect_conveyor_outlines import fresh_seeds
    from conveyor_general_training import check_order, rates
    from train_conveyor_shape_vision import all_recipes, STOCK_44
    from train_conveyor_sorting import order

    target = runs / source.name.replace("conveyor_refined_", "conveyor_fast_landing_", 1)
    seed = fresh_seeds(runs, tuple(design["schedule"]))
    target.mkdir()
    snapshot = target / "source_snapshot"
    snapshot.mkdir()
    paths = local_sources(project, spec)
    paths.update({name: HERE / name for name in ("trial.py", "design.json")})
    root = Path(os.environ["ISAAC_PATH"])
    robot_usd = Path(os.environ.get("CUP_CELL_FRANKA_USD", root / "assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda"))
    robot_urdf = root / "exts/isaacsim.asset.importer.urdf/data/urdf/robots/franka_description/robots/panda_arm_hand.urdf"
    rig_assets = {str(path): sha(path) for path in (robot_usd, robot_urdf)}
    parents = {"active": active, "prior": prior, "standard": source / "candidate.json"}
    for name, path in paths.items():
        shutil.copyfile(path, snapshot / name)
    for name, path in parents.items():
        shutil.copyfile(path, target / (name + ".json"))
    parent_data = read(target / "standard.json")
    for name, overrides in design["profiles"].items():
        require(set(overrides) == {"conveyor_return", "conveyor_landing"}, "Unexpected model override")
        write(target / (name + ".json"), dict(parent_data, **overrides))
    source_hashes = {name: sha(path) for name, path in paths.items()}
    model_hashes = {name: sha(target / (name + ".json")) for name in (*parents, *design["profiles"])}
    write(target / "protocol.json", dict(created_utc=utc(), pid=os.getpid(), seeds=seed, design=design,
          sources=source_hashes, inputs=spec["input_hashes"], source_run=source.name,
          parent_protocol_sha256=sha(source / "protocol.json"), parent_freeze_sha256=sha(source / "freeze.json"),
          initial_models=model_hashes, runtime=sys.version, robot_description_files=rig_assets))
    def integrity():
        for path, expected in rig_assets.items():
            require(sha(Path(path)) == expected, "Rig asset changed: " + path)
        for name, path in paths.items():
            require(sha(path) == sha(snapshot / name) == source_hashes[name], "Source changed: " + name)
        for name, path in parents.items():
            require(sha(path) == model_hashes[name], "Live parent changed: " + name)
        for name, expected in model_hashes.items():
            require(sha(target / (name + ".json")) == expected, "Checkpoint changed: " + name)
        for name, expected in spec["input_hashes"].items():
            require(sha(runs / name) == expected, "Source input changed: " + name)
    print("FAST LANDING", target, seed, flush=True)
    results, gates = {}, {}
    app = None
    status = 1
    try:
        integrity()
        from isaacsim import SimulationApp
        app = SimulationApp({"headless":True, "renderer":"RayTracedLighting", "extra_args":[
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        from conveyor_general_stock import EXTRA_STOCK
        from conveyor_sorting_scene import ConveyorRig
        rig = ConveyorRig(app, False, extra_parts=EXTRA_STOCK)
        def execute(stage, role):
            checkpoint = target / (role + ".json")
            folder = stage + "_" + role
            require(sha(checkpoint) == model_hashes[role], "Checkpoint changed before order")
            write(target / ("start_" + folder + ".json"), dict(utc=utc(), seed=seed[stage], model_sha256=sha(checkpoint)))
            summary, _ = order(rig, target, folder, seed[stage], 44, checkpoint, recipes_fn=all_recipes)
            check = check_order(target / folder, summary, seed[stage], checkpoint, all_recipes, 44)
            ledger = target / folder / "results.jsonl"
            for line in ledger.read_bytes().splitlines():
                row = json.loads(line)
                require(row["expected"] == STOCK_44[row["name"]][0], "Incorrect grading class")
            check["evidence_sha256"] = {p.name: sha(p) for p in (target / folder).iterdir() if p.is_file()}
            check["completed_utc"] = utc()
            results.setdefault(stage, {})[role] = check
            write(target / ("checked_" + folder + ".json"), check)
            print("CHECKED", folder, summary["strict"], "/44", summary["physics_s"], "physical s", flush=True)

        for stage in ("development_a", "development_b"):
            for role in design["schedule"][stage]:
                execute(stage, role)
        ranks = {name: rank([results[s][name]["summary"] for s in ("development_a","development_b")])
                 for name in design["profiles"]}
        winner = max(ranks, key=ranks.get)
        integrity()
        shutil.copyfile(target / (winner + ".json"), target / "candidate.json")
        model_hashes["candidate"] = sha(target / "candidate.json")
        write(target / "freeze.json", dict(frozen_utc=utc(), selected=winner, development_ranks=ranks,
              candidate_sha256=model_hashes["candidate"], standard_sha256=model_hashes["standard"],
              prior_sha256=model_hashes["prior"], active_sha256=model_hashes["active"]))
        for stage in EVAL:
            for role in design["schedule"][stage]:
                execute(stage, role)
            gates[stage] = gate(results[stage], design["minimum_speed_ratio"])
            if stage == "validation" and not all(gates[stage].values()):
                break
        integrity()
        for stage, group in results.items():
            for role, check in group.items():
                for name, h in check["evidence_sha256"].items():
                    require(sha(target / (stage+"_"+role) / name) == h, "Order evidence changed")
        test_metrics = {r: rates([results[s][r] for s in TESTS]) for r in ("candidate","prior","active")} if "test_c" in results else {}
        count = sum(len(g) for g in results.values())
        require(count in (7,16), "Incorrect number of completed orders")
        write(target / "assessments.json", results)
        write(target / "summary.json", dict(complete=True, completed_utc=utc(), physical_orders=count, attempts=count*44,
              test_metrics=test_metrics, gates=gates, test_unlocked="test_c" in results, eligible=len(gates)==4
              and all(all(g.values()) for g in gates.values()), candidate_sha256=model_hashes["candidate"],
              prior_sha256=model_hashes["prior"], active_sha256=model_hashes["active"], selected=winner,
              deployment="External independent audit required; this experiment does not modify the default."))
        print("COMPLETE", gates, flush=True)
        status = 0
    except BaseException:
        write(target / "error.json", dict(utc=utc(), completed_orders=sum(len(g) for g in results.values()), error=traceback.format_exc()))
        raise
    finally:
        if app is not None:
            app.close(exit_code=status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Run real orders once; default is read-only preflight")
    args = parser.parse_args()
    sdk = Path(os.environ.get("ISAAC_PATH") or os.environ["ISAAC_SIM_ROOT"]).resolve()
    os.environ.setdefault("ISAAC_PATH", str(sdk))
    project = HERE.parents[1]
    sys.path.insert(0, str(project))
    from incremental_sorting import exclusive
    from run_conveyor_sorting import setup_paths
    runs, _ = setup_paths()
    source = args.source.resolve()
    design = read(HERE / "design.json")
    def verify():
        spec, final, active, prior = validate_inputs(project, runs, source, design)
        return spec, needed(runs, source, final), active, prior
    if not args.execute:
        _, active_condition, _, _ = verify()
        print("Read-only preflight passed. Conditional follow-up needed:", active_condition)
        return
    with exclusive(runs / "conveyor_models"):
        spec, active_condition, active, prior = verify()
        if active_condition:
            launch(runs, project, source, design, spec, active, prior)
        else:
            print("Standard candidate already met both goals. No additional orders.")


if __name__ == "__main__":
    main()
