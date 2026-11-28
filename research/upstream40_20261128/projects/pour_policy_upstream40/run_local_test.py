"""Frozen local upstream40 validation/test after separate bounded engineering phases.

The formal24 cases are separate from the original5 and at most16 new local engineering attempts. A previously
audited engineering selection freezes both profiles before validation; only
successful validation can authorize the final frozen independent tests.
No controller fitting, retuning, fallback or physics initialization occurs in
the pure inventory/matrix preflight helpers or --dry-run.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ADAPTIVE = ROOT / "projects/pour_policy_adaptive_learning"
CONTROL = PROFILE = PROFILE_SHA256 = CURRENT_SEED = None
SPACING = .0027
COARSE = {"prepare_fraction": 1., "dose_tilt_deg_s": 24.8, "return_fraction": 1.,
          "tail_lead_s": .26, "stop_bias_ml": 10., "max_dose_u_accel": 6.}
KIND = "upstream40_local_retract_closedloop_validation_v2"
PROFILE_KIND = "upstream40_local_explicit_profiles_v1"
PLAN_KIND = "upstream40_local_preregistration_v1"
POLICY_KEYS = {"enable_retry", "first_approach_tilt_deg", "retry_approach_tilt_deg", "coarse_dose_tilt_deg_s",
               "coarse_retract_tilt_deg_s", "coarse_retract_u_accel_cap", "coarse_stop_reserve_ml"}
VALIDATION_SEEDS = (201101, 201102)
TEST_SEEDS = tuple(range(201301, 201311))
TASK = {"absolute_tolerance_ml": .5, "deadline_physical_seconds": 24., "home_quiet_frames": 12,
        "peak_all_label_spill_particles": 1, "post_physical_seconds": 2., "original_strict_relative_tolerance": .001}
import task_score_local as task_score


def need(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON: " + value)
    need(Path(path).is_file(), "Required finalized input/checkpoint is missing: " + Path(path).name)
    return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=reject)


def inside(root, relative):
    need(isinstance(relative, str) and relative, "A relative artifact name is required")
    path = (Path(root) / relative).resolve()
    need(path.is_relative_to(Path(root).resolve()), "Artifact escapes its declared root")
    return path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(temporary, path)


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def utc(value):
    need(isinstance(value, str), "A frozen checkpoint needs an explicit UTC creation time")
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    need(moment.tzinfo is not None, "Checkpoint time must include its UTC offset")
    return moment.astimezone(timezone.utc)


def validate_profiles(profiles):
    need(isinstance(profiles, dict) and set(profiles) == {"baseline", "candidate"},
         "Keep both frozen baseline/candidate profiles")
    fixed = {"enable_retry": True, "first_approach_tilt_deg": 87.1,
             "retry_approach_tilt_deg": 87.2, "coarse_dose_tilt_deg_s": 24.8}
    for role, policy in profiles.items():
        need(isinstance(policy, dict) and set(policy) == POLICY_KEYS,
             "Each profile needs all seven explicitly declared parameters")
        need(policy["enable_retry"] is True and all(numeric(policy[key]) and policy[key] == value
             for key, value in fixed.items() if key != "enable_retry"), "Actual target-side first/retry/coarse settings changed")
        need(numeric(policy["coarse_retract_u_accel_cap"]) and numeric(policy["coarse_stop_reserve_ml"]),
             "Explicit finite retract acceleration/reserve required")
        if role == "baseline":
            need(policy["coarse_retract_tilt_deg_s"] is None
                 and policy["coarse_retract_u_accel_cap"] == 6. and policy["coarse_stop_reserve_ml"] == 0.,
                 "Baseline is the exact legacy None/6/0 profile")
        else:
            need(numeric(policy["coarse_retract_tilt_deg_s"]) and 28. <= policy["coarse_retract_tilt_deg_s"] <= 31.
                 and policy["coarse_retract_u_accel_cap"] == 3. and 0. <= policy["coarse_stop_reserve_ml"] <= 12.,
                 "The previously selected local28..31/3 reserve must be explicit in[0,12]mL")
    return profiles


def validate_matrix(matrix):
    need(isinstance(matrix, dict) and matrix.get("draft") is False,
         "A finalized upstream40 formal stage matrix is required")
    stage = matrix.get("stage")
    need(stage in ("validation", "test"), "Formal phases are only validation and test")
    profiles = validate_profiles(matrix.get("profiles"))
    cases = matrix.get("cases")
    need(isinstance(cases, list) and len(cases) == (4 if stage == "validation" else 20),
         "Every predeclared formal condition must remain")
    conditions, identifiers = set(), set()
    for row in cases:
        name, seed, role = row["case_id"], row["seed"], row["role"]
        need(isinstance(name, str) and 0 < len(name) <= 100 and name not in identifiers
             and all(c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name),
             "Unique safe case identity required")
        identifiers.add(name)
        need(numeric(row["target_ml"]) and row["target_ml"] == 40. and type(seed) is int,
             "The actual40mL request and explicit integer seed are required")
        need(role in profiles and row["candidate_id"] == row["profile_key"] == role
             and row["policy"] == profiles[role], "A condition changed its frozen role/profile")
        need(row["split"] == ("development" if stage == "validation" else "test"),
             "Engineering/validation data cannot be relabelled independent test")
        need((seed, role) not in conditions, "Duplicate paired condition")
        conditions.add((seed, role))
    seeds = VALIDATION_SEEDS if stage == "validation" else TEST_SEEDS
    need(conditions == {(seed, role) for seed in seeds for role in ("baseline", "candidate")},
         "Fresh predeclared paired seed set differs")
    return cases


def validate_plan(plan):
    need(isinstance(plan, dict) and plan.get("kind") == PLAN_KIND and plan.get("draft") is False,
         "The finalized preregistered upstream40 formal plan is required")
    need(plan.get("target_ml") == 40. and plan.get("task") == TASK
         and plan.get("maximum_actual_cases") == 24 and plan.get("maximum_engineering_cases") == 21
         and plan.get("initial_engineering_cases") == 5 and plan.get("maximum_local_engineering_cases") == 16,
         "Formal24, original5 and local16 engineering budgets must not be combined or relaxed")
    stages = plan.get("stages", {})
    need(set(stages) == {"validation", "test"}
         and stages["validation"]["cases"] == 4 and tuple(stages["validation"]["seeds"]) == VALIDATION_SEEDS
         and stages["test"]["cases"] == 20 and tuple(stages["test"]["seeds"]) == TEST_SEEDS,
         "Formal validation/test budget or fresh seeds changed")
    need(plan.get("protected_file_count") == 66, "All66 earlier-version bindings are required")
    return plan


def dependencies():
    for path in list((ROOT / "extscache").glob("omni.kit.pip_archive-*/pip_prebundle")) + [ROOT / "exts/omni.pip.compute/pip_prebundle"]:
        if path.is_dir():
            sys.path.insert(0, str(path))


def formal_inventory(profile_file):
    """Pure CPU current-file inventory, before any checkpoint/SDK initialization."""
    dependencies()
    profile_file = Path(profile_file).resolve()
    need(profile_file.is_relative_to(HERE.resolve()), "Formal profiles must be a named project input")
    profile = read(profile_file)
    need(profile.get("kind") == PROFILE_KIND, "Wrong explicit profile kind")
    validate_profiles(profile.get("profiles"))
    plan = validate_plan(read(HERE / "experiment_plan_002.json"))
    protected_file = inside(ROOT, plan["protected_versions_file"])
    need(sha(protected_file) == plan["protected_versions_raw_sha256"], "Protected66 manifest changed")
    protected = read(protected_file)["files_sha256"]
    need(len(protected) == 66, "Protected inventory must contain66 earlier files")
    for relative, digest in protected.items():
        need(sha(inside(ROOT, relative)) == digest, "An earlier version changed: " + relative)
    evidence = load("upstream_local_formal_cpu_evidence", ROOT / "projects/pour_policy_training_v9/run_fine_search.py")
    gm = load("upstream_local_formal_cpu_geometry", ROOT / "assets/robot_testtube_pour/scripts/mouth_pivot_lift_geometry.py")
    geometry = gm.load_geometry(gm.DEFAULT_CACHE_FILE, gm.DEFAULT_CACHE_SHA256)
    source_names = tuple(dict.fromkeys((*evidence.SOURCE_NAMES,
        "projects/pour_policy_training_v10/range_control.py",
        *("projects/pour_policy_adaptive_learning/" + name for name in
          ("response_control.py", "cycle_control.py", "response_samples.py", "response_env.py", "cycle_env.py")),
        "projects/pour_policy_balanced40/balanced_control.py",
        "projects/pour_policy_upstream40/upstream_control.py",
        "projects/pour_policy_upstream40/upstream_gate_control.py",
        "projects/pour_policy_upstream40/upstream_local_control.py",
        "projects/pour_policy_upstream40/run_local_test.py",
        "projects/pour_policy_upstream40/task_score_local.py")))
    sources = {name: sha(ROOT / name) for name in source_names}
    inputs = dict(geometry.INPUT_SHA256)
    inputs[Path(geometry.CACHE_FILE).relative_to(ROOT).as_posix()] = geometry.CACHE_SHA256
    ancestor = ROOT / "projects/pour_policy_training_v3/fast_path_smooth_cache.npz"
    inputs[ancestor.relative_to(ROOT).as_posix()] = sha(ancestor)
    inputs[profile_file.relative_to(ROOT).as_posix()] = sha(profile_file)
    inputs[protected_file.relative_to(ROOT).as_posix()] = sha(protected_file)
    formal_plan = HERE / "experiment_plan_002.json"
    inputs[formal_plan.relative_to(ROOT).as_posix()] = sha(formal_plan)
    local_plan = inside(ROOT, plan["engineering_plan_file"])
    need(local_plan == HERE / "engineering_plan_002.json"
         and sha(local_plan) == plan["engineering_plan_raw_sha256"], "Frozen local engineering plan changed")
    inputs[local_plan.relative_to(ROOT).as_posix()] = sha(local_plan)
    guis = {name: sha(ROOT / name) for name in (
        "assets/robot_testtube_pour/policy/precision_v2.json",
        "assets/robot_testtube_pour/policy/target_volume_policy.json",
        "assets/robot_testtube_pour/policy/target_volume_candidate.json")}
    need(len(sources) == 31 and len(inputs) == 10 and len(guis) == 3,
         "The exact formal31 source/ten input/three GUI closure differs")
    return {"source_sha256": sources, "input_sha256": inputs, "gui_sha256": guis,
            "protected_file_sha256": protected}


def TargetPourController(geometry, target_ml, spacing, policy):
    profile = CONTROL.CorrectionPolicy(dict(COARSE), target_ml=target_ml, deadline_s=24.,
        profile_id=PROFILE["profile_id"], profile_sha256=PROFILE_SHA256, condition_seed=CURRENT_SEED, **policy)
    controller = CONTROL.TargetPourController(geometry, target_ml=target_ml, spacing=spacing, policy=profile)
    need(Path(sys.modules[type(controller).__module__].__file__).resolve() == Path(CONTROL.__file__).resolve(),
         "Actual formal actor differs from its frozen gate source")
    return controller


def preflight_checkpoint(experiment, matrix, profiles, inventories):
    selection_file = experiment / "engineering_selection.json"
    need(matrix.get("engineering_selection_sha256") == sha(selection_file),
         "Every formal stage must bind its frozen engineering selection")
    selection = read(selection_file)
    need(selection.get("kind") == "upstream40_local_engineering_selection_v1"
         and selection.get("engineering_gate_passed") is True
         and selection.get("selected_profile_key") == "candidate" and selection.get("profiles") == profiles
         and selection.get("selected_coarse_stop_reserve_ml") == profiles["candidate"]["coarse_stop_reserve_ml"]
         and selection.get("selected_coarse_retract_tilt_deg_s") == profiles["candidate"]["coarse_retract_tilt_deg_s"]
         and selection.get("test_used_for_selection") is False,
         "The four-known-condition engineering gate/previous choice differs")
    need(utc(selection["created_at_utc"]) < datetime.now(timezone.utc),
         "Engineering selection must already be frozen before any formal reset")
    for key, value in inventories.items():
        need(selection.get(key) == value, "Formal inventory changed after engineering selection: " + key)
    strategy = None
    if matrix["stage"] == "test":
        strategy_file = experiment / "fixed_strategy.json"
        need(matrix.get("fixed_strategy_sha256") == sha(strategy_file), "Test must bind the frozen post-validation strategy")
        strategy = read(strategy_file)
        need(strategy.get("kind") == "upstream40_local_frozen_strategy_v1" and strategy.get("validation_gate_passed") is True
             and strategy.get("profiles") == profiles and strategy.get("selected_profile_key") == "candidate"
             and strategy.get("engineering_selection_sha256") == sha(selection_file)
             and strategy.get("test_used_for_selection") is False,
             "Test strategy was retuned, replaced or not validation-passed")
        need(utc(selection["created_at_utc"]) < utc(strategy["created_at_utc"]) < datetime.now(timezone.utc),
             "Post-validation strategy must freeze after engineering selection and before any test reset")
        for key, value in inventories.items():
            need(strategy.get(key) == value, "Formal inventory changed after validation freeze: " + key)
    return selection, strategy


def main():
    global CONTROL, PROFILE, PROFILE_SHA256, CURRENT_SEED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    matrix = read(args.matrix)
    cases = validate_matrix(matrix)
    experiment_plan = HERE / "experiment_plan_002.json"
    plan_record = validate_plan(read(experiment_plan))
    need(matrix.get("experiment_plan_sha256") == sha(experiment_plan), "Matrix must bind the final formal plan")
    output = args.output.resolve()
    permitted = (ROOT / "droplet_out/pour_policy_upstream40").resolve()
    need(output.is_relative_to(permitted) and output.parent != permitted and output.name == matrix["stage"],
         "Use a named immutable upstream40 experiment/stage output")
    need(not output.exists() or not any(output.iterdir()), "Existing formal evidence cannot be overwritten")
    profile_file = inside(ROOT, matrix["profile_file"])
    PROFILE = read(profile_file)
    need(PROFILE.get("kind") == PROFILE_KIND and PROFILE.get("profiles") == matrix["profiles"],
         "Matrix profiles differ from their static input")
    PROFILE_SHA256 = sha(profile_file)
    inventories = formal_inventory(profile_file)
    selection, strategy = preflight_checkpoint(output.parent, matrix, PROFILE["profiles"], inventories)
    sources, inputs, guis, protected = (inventories[key] for key in
        ("source_sha256", "input_sha256", "gui_sha256", "protected_file_sha256"))
    protected_file = inside(ROOT, plan_record["protected_versions_file"])
    dependencies()
    evidence = load("upstream_local_formal_original_evidence", ROOT / "projects/pour_policy_training_v9/run_fine_search.py")
    evidence.OUT = output
    gm = load("upstream_local_formal_geometry", ROOT / "assets/robot_testtube_pour/scripts/mouth_pivot_lift_geometry.py")
    geometry = gm.load_geometry(gm.DEFAULT_CACHE_FILE, gm.DEFAULT_CACHE_SHA256)
    CONTROL = load("upstream_local_formal_actor", HERE / "upstream_local_control.py")
    samples = load("upstream_local_formal_sample_schema", ADAPTIVE / "response_samples.py")
    for case in cases:
        CURRENT_SEED = case["seed"]
        TargetPourController(geometry, case["target_ml"], SPACING, case["policy"])
    points, labels = geometry.initial_water_points(SPACING)
    need(len(points) == 11625 and int(sum(labels == 1)) == 2880, "Initial fixed particle identities changed")
    plan = {"kind": KIND, "controller_source": "projects/pour_policy_upstream40/upstream_local_control.py",
        "collector_source": "projects/pour_policy_upstream40/run_local_test.py", "created_at_utc": now(),
        "matrix": matrix, "matrix_raw_sha256": sha(args.matrix), "deadline_s": 24., "relative_tolerance": .001,
        "refine_task_kind": task_score.TASK_KIND, "refine_absolute_tolerance_ml": .5,
        "easy_absolute_tolerance_ml": 1., "v2_feedback_principle_not_original_controller": True,
        "profiles": matrix["profiles"], "profile_raw_sha256": PROFILE_SHA256,
        "experiment_plan_sha256": sha(experiment_plan), "protected_manifest_raw_sha256": sha(protected_file),
        "engineering_selection_sha256": sha(output.parent / "engineering_selection.json"),
        "engineering_cases_are_separate_from_formal24": True, "maximum_formal_cases": 24,
        "maximum_engineering_cases": 21, "initial_engineering_cases": 5, "maximum_local_engineering_cases": 16, "collector_fits_or_selects_policy": False,
        "retry_only_after_actual_settled_deficiency": True, "first_approach_fixed_deg": 87.1,
        "retry_approach_fixed_deg": 87.2, "coarse_dose_fixed_deg_s": 24.8,
        "upstream_retract_and_explicit_stop_reserve_experiment": True,
        "actual_target_ml_unchanged": 40., "original_strict_standard_unchanged": True,
        "peak_all_label_spill_limit": 1, "spacing_m": SPACING, "particle_ml": SPACING ** 3 * 1e6,
        "total_particles": 11625, "source_particles": 2880, "initial_source_ml": 56.68704,
        "post_seconds": 2., "solver": "unchanged_live_PBF_60Hz_pressure6_min4_graph_off",
        "measurement": "actual_full_R_particle_mass_not_scale_or_torque", **inventories,
        "collection_task_success_not_required": True, "phase_training_time_not_hidden": True,
        "no_saved_liquid_replay": True}
    plan["protocol_id"] = hashlib.sha256(json.dumps(plan, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if args.dry_run:
        print(json.dumps(plan, indent=2)); return
    for name, digest in {**sources, **inputs, **guis, **protected}.items():
        if sha(ROOT / name) != digest:
            raise RuntimeError("Input changed before launch: " + name)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "worker.lock"
    with lock.open("x", encoding="utf8") as stream:
        json.dump({"pid": os.getpid(), "command": sys.argv, "started_at_utc": now()}, stream)
    rows = []
    try:
        write(output / "protocol.json", plan)
        for key, folder in (("source_sha256", "source_snapshot"), ("input_sha256", "input_snapshot")):
            for name, digest in plan[key].items():
                destination = output / folder / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
                if sha(destination) != digest:
                    raise RuntimeError("Snapshot changed: " + name)
        for name, digest in protected.items():
            if name in sources or name in inputs or name in guis:
                continue
            destination = output / "protected_snapshot" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
            if sha(destination) != digest:
                raise RuntimeError("Protected version snapshot changed: " + name)
        write(output / "matrix.json", matrix)
        write(output / "job_state.json", {"state": "starting", "pid": os.getpid(), "started_at_utc": now()})
        sdk = load("response_sdk", ROOT / "train_target_volume_policy.py")
        write(output / "versions.json", sdk.configure_sdk())
        environment = load("response_environment", ADAPTIVE / "cycle_env.py")
        env = environment.CycleEnv(geometry=geometry, control=sys.modules[__name__], spacing=SPACING)
        for case in cases:
            for name, digest in {**sources, **inputs, **guis, **protected}.items():
                if sha(ROOT / name) != digest:
                    raise RuntimeError("Frozen runtime changed: " + name)
            CURRENT_SEED = case["seed"]
            identifier = case["case_id"]
            trace = output / "traces" / (identifier + ".steps.jsonl.gz")
            post_path = trace.with_name(identifier + ".post.jsonl.gz")
            write(output / "job_state.json", {"state": "running", "pid": os.getpid(), "current_episode": identifier})
            write(output / "progress.json", {"state": "running", "pid": os.getpid(),
                "completed": len(rows), "budget": len(cases), "current_episode": identifier})
            print("START " + identifier, flush=True)
            started, wall = now(), time.perf_counter()
            result = env.run_episode(case["target_ml"], case["seed"], policy=case["policy"],
                                     randomize=True, record_path=trace)
            status = dict(env.last_controller.status)
            action_events = json.loads(json.dumps(env.last_controller.response_events, allow_nan=False))
            post = None
            if result["valid_physics"]:
                try:
                    post = env.post_observe(post_path)
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    post = {"error": repr(error), "all_states_finite": False,
                        "mass_array_unchanged": False, "maximum_received_change_ml": None,
                        "end_physical_time_s": float(env.fluid.time),
                        "measurement_basis": "failed_post_not_acceptance"}
            peak = env.max_all_label_spilled_particles
            row = {"episode_id": identifier, "stage": matrix["stage"], "role": case["role"],
                "candidate_id": case["candidate_id"], "profile_key": case["profile_key"],
                "split": case["split"], "group_id": "seed_" + str(case["seed"]),
                "target_ml": case["target_ml"], "seed": case["seed"],
                "declared_policy": case["policy"], "protocol_id": plan["protocol_id"],
                "started_at_utc": started, "completed_at_utc": now(), "result": result,
                "status": status, "assessment": evidence.assessment(result, status, peak, post),
                "strict_assessment": samples.strict_assessment(result, status, peak, post),
                "post_observation": post, "motion_metrics": dict(env.fast_metrics),
                "wall_seconds": time.perf_counter() - wall,
                "response_events": action_events,
                "physics_fingerprint": hashlib.sha256(json.dumps({"sources": sources,
                    "inputs": inputs, "spacing": SPACING}, sort_keys=True).encode()).hexdigest(),
                "artifacts": {p.relative_to(output).as_posix(): sha(p)
                              for p in (trace, post_path) if p.is_file()}}
            row["response_samples"] = samples.samples_from_events(row)
            row["refine_assessment"] = task_score.assess(result, row["strict_assessment"])
            row["easy_assessment"] = task_score.easy_assess(result, row["strict_assessment"])
            write(output / "completed" / (identifier + ".json"), row)
            with (output / "episodes.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            evidence.validate_row(row)
            print(json.dumps({"id": identifier, "dose_ml": result["received_ml"],
                "physical_s": result["physical_time_s"], "responses": len(row["response_samples"]),
                "strict_task": row["strict_assessment"]}, allow_nan=False), flush=True)
            if not row["assessment"]["valid_evidence"]:
                raise RuntimeError("Invalid numerical/measurement evidence; stop and preserve case")
        for name, digest in {**sources, **inputs, **guis, **protected}.items():
            if sha(ROOT / name) != digest:
                raise RuntimeError("Completed runtime changed: " + name)
        data = [sample for row in rows for sample in row["response_samples"]]
        with (output / "responses.jsonl").open("x", encoding="utf8") as stream:
            for sample in data:
                stream.write(json.dumps(sample, allow_nan=False) + "\n")
        write(output / "summary.json", {"complete": True, "kind": plan["kind"],
            "protocol_id": plan["protocol_id"], "episodes": len(rows), "response_samples": len(data),
            "responses_sha256": sha(output / "responses.jsonl"),
            "strict_task_passes": sum(row["strict_assessment"]["feasible"] for row in rows),
            "easy_task_passes": sum(row["easy_assessment"]["feasible"] for row in rows),
            "refine_task_passes": sum(row["refine_assessment"]["feasible"] for row in rows),
            "stage": matrix["stage"],
            "new_goal_policy_trained": False, "gui_deployment": False})
        write(output / "progress.json", {"state": "complete", "completed": len(rows), "budget": len(cases)})
        write(output / "job_state.json", {"state": "complete", "pid": None, "completed_at_utc": now()})
    except BaseException as error:
        write(output / "job_state.json", {"state": "failed", "pid": None,
            "completed": len(rows), "error": repr(error), "at_utc": now()})
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
