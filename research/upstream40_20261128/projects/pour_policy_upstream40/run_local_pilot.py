"""Second, separately bounded40mL coarse-stop/retract engineering; no holdout or deployment claim."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONTROL = None
CONFIG_SHA = None
CURRENT_SEED = None
PROFILE_ID = None
SPACING = .0027
COARSE = {"prepare_fraction": 1., "dose_tilt_deg_s": 24.8, "return_fraction": 1.,
          "tail_lead_s": .26, "stop_bias_ml": 10., "max_dose_u_accel": 6.}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON: " + value)
    return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=reject)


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


def TargetPourController(geometry, target_ml, spacing, policy):
    profile = CONTROL.CorrectionPolicy(dict(COARSE), target_ml=target_ml, deadline_s=24.,
        profile_id=PROFILE_ID, profile_sha256=CONFIG_SHA, condition_seed=CURRENT_SEED, **policy)
    controller = CONTROL.TargetPourController(geometry, target_ml=target_ml, spacing=spacing, policy=profile)
    if Path(sys.modules[type(controller).__module__].__file__).resolve() != Path(CONTROL.__file__).resolve():
        raise ValueError("Actual pilot controller ownership differs")
    return controller


def validate_config(config):
    if (config.get("kind") != "upstream40_local_engineering_pilot_v1" or config.get("draft") is not False
            or config.get("development_only") is not True):
        raise ValueError("A finalized bounded development configuration is required")
    names = {"projects/pour_policy_upstream40/upstream_local_control.py"}
    if config.get("controller_source") not in names:
        raise ValueError("Explicit reviewed controller source required")
    cases = config.get("cases")
    if (not isinstance(cases, list) or not 1 <= len(cases) <= 6
            or config.get("maximum_actual_cases") != len(cases)
            or type(config.get("diagnostics")) is not bool):
        raise ValueError("Keep every predeclared engineering case; maximum six")
    if config["diagnostics"] and len(cases) != 1:
        raise ValueError("A single-case diagnostic has one independently finalized artifact set")
    ids = set()
    for case in cases:
        name, policy = case["case_id"], case["policy"]
        if (not isinstance(name, str) or not name or len(name) > 100 or name in ids
                or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name)
                or type(case["seed"]) is not int or case["seed"] not in (197304, 198304, 198403, 199308)
                or case["target_ml"] != 40. or type(case["target_ml"]) not in (int, float)):
            raise ValueError("Unique named40mL seen-development cases required")
        ids.add(name)
        if case.get("role") not in ("baseline", "candidate"):
            raise ValueError("Explicit baseline/candidate role required")
        fixed = {"enable_retry": True, "first_approach_tilt_deg": 87.1,
                 "retry_approach_tilt_deg": 87.2, "coarse_dose_tilt_deg_s": 24.8}
        if any(type(policy.get(k)) is not type(v) or policy.get(k) != v for k, v in fixed.items()):
            raise ValueError("Keep first87.1/retry87.2/coarse24.8 and conditional retry fixed")
        extra = set(policy) - set(fixed)
        if config["controller_source"].endswith("balanced_control.py"):
            if extra:
                raise ValueError("Original baseline has no retract override")
        elif config["controller_source"].endswith("upstream_local_control.py"):
            if extra != {"coarse_retract_tilt_deg_s", "coarse_retract_u_accel_cap", "coarse_stop_reserve_ml"}:
                raise ValueError("Declare the physical coarse stop reserve and both retract parameters")
        elif extra != {"coarse_retract_tilt_deg_s", "coarse_retract_u_accel_cap"}:
            raise ValueError("Declare both new retract parameters explicitly")
    seeds = [case["seed"] for case in cases]
    if (seeds != [199308] and (len(seeds) != 3 or set(seeds) != {197304, 198304, 198403})):
        raise ValueError("Each local profile has one known first check or exactly three distinct remaining seen cases")
    if any(case["policy"] != cases[0]["policy"] for case in cases):
        raise ValueError("One local profile index cannot contain mixed policies")
    if type(config.get("local_profile_index")) is not int or not 1 <= config["local_profile_index"] <= 4:
        raise ValueError("An explicit integer local profile index1..4 is required")
    if len(cases) == 3:
        relative = config.get("first_check_run")
        if not isinstance(relative, str):
            raise ValueError("The three remaining cases require their audited passing first check")
        first_run = (ROOT / relative).resolve()
        allowed = (ROOT / "droplet_out/pour_policy_upstream40").resolve()
        if not first_run.is_relative_to(allowed) or first_run == allowed:
            raise ValueError("First-check evidence escapes the local experiment output")
        audit_path = first_run / "independent_audit.json"
        if sha(audit_path) != config["first_check_audit_sha256"]:
            raise ValueError("The actual first-check independent audit changed")
        audit = read(audit_path)
        audited = audit.get("input_artifact_sha256", {})
        required = {"episodes.jsonl", "protocol.json", "summary.json", "job_state.json", "versions.json"}
        if not required.issubset(audited):
            raise ValueError("The first-check audit must bind its original journal/protocol/completion files")
        for name, digest in audited.items():
            artifact = (first_run / name).resolve()
            if not artifact.is_relative_to(first_run) or sha(artifact) != digest:
                raise ValueError("Audited first-check evidence changed: " + name)
        summary, job = read(first_run / "summary.json"), read(first_run / "job_state.json")
        rows = [json.loads(line) for line in (first_run / "episodes.jsonl").read_text().splitlines() if line.strip()]
        for row in rows:
            if read(first_run / "completed" / (row["episode_id"] + ".json")) != row:
                raise ValueError("First-check completed sidecar differs from its audited journal")
            for name, digest in row["artifacts"].items():
                artifact = (first_run / name).resolve()
                if not artifact.is_relative_to(first_run) or sha(artifact) != digest:
                    raise ValueError("First-check raw action/post/diagnostic evidence changed: " + name)
        if (audit.get("complete") is not True or audit.get("pass") is not True
                or summary.get("complete") is not True or job.get("state") != "complete"
                or job.get("pid") is not None or (first_run / "worker.lock").exists()
                or len(rows) != 1 or rows[0]["seed"] != 199308
                or rows[0]["declared_policy"] != cases[0]["policy"]
                or rows[0]["refine_assessment"]["feasible"] is not True
                or read(first_run / "protocol.json")["config"]["local_profile_index"] != config["local_profile_index"]):
            raise ValueError("The exact same local profile must pass its complete audited first check")
    return cases


def main():
    global CONTROL, CURRENT_SEED, CONFIG_SHA, PROFILE_ID
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    cases = validate_config(config)
    engineering_plan_path = HERE / "engineering_plan_002.json"
    if sha(engineering_plan_path) != config["engineering_plan_raw_sha256"]:
        raise ValueError("New bounded local engineering plan changed")
    local_plan = read(engineering_plan_path)
    if (local_plan["kind"] != "upstream40_local_joint_engineering_plan_v1"
            or local_plan["draft"] is not False or local_plan["maximum_local_profiles"] != 4
            or local_plan["maximum_actual_local_engineering_cases"] != 16
            or not 1 <= config["local_profile_index"] <= 4):
        raise ValueError("Separate four-profile/sixteen-case local budget required")
    for case in cases:
        policy = case["policy"]
        if (policy["coarse_retract_tilt_deg_s"] is None
                or not 28. <= policy["coarse_retract_tilt_deg_s"] <= 31.
                or policy["coarse_retract_u_accel_cap"] != 3.
                or not 0. <= policy["coarse_stop_reserve_ml"] <= 12.):
            raise ValueError("Explicit bounded reserve/local retract profile required")
    CONFIG_SHA, PROFILE_ID = sha(args.config), config["profile_id"]
    output = args.output.resolve()
    allowed = (ROOT / "droplet_out/pour_policy_upstream40").resolve()
    if not output.is_relative_to(allowed) or output == allowed or (output.exists() and any(output.iterdir())):
        raise ValueError("Use a fresh named upstream40 directory; existing evidence is immutable")
    protected_path = HERE / "proposed_protection.json"
    if sha(protected_path) != config["protected_inventory_sha256"]:
        raise ValueError("Original66 inventory changed")
    protected = read(protected_path)["files_sha256"]
    if len(protected) != 66:
        raise ValueError("All66 prior bindings must remain")
    for name, digest in {**protected, **config["known_reference_sha256"]}.items():
        if sha(ROOT / name) != digest:
            raise ValueError("Prior evidence/source changed: " + name)
    if sha(ROOT / config["controller_source"]) != config["controller_source_sha256"]:
        raise ValueError("Reviewed control source changed")
    for directory in list((ROOT / "extscache").glob("omni.kit.pip_archive-*/pip_prebundle")) + [
            ROOT / "exts/omni.pip.compute/pip_prebundle"]:
        if directory.is_dir():
            sys.path.insert(0, str(directory))
    evidence = load("upstream_original_evidence", ROOT / "projects/pour_policy_training_v9/run_fine_search.py")
    evidence.OUT = output
    score = load("upstream_halfml_task", ROOT / "projects/pour_policy_balanced40/task_score.py")
    samples = load("upstream_cycle_samples", ROOT / "projects/pour_policy_adaptive_learning/response_samples.py")
    geometry_module = load("upstream_geometry", ROOT / "assets/robot_testtube_pour/scripts/mouth_pivot_lift_geometry.py")
    geometry = geometry_module.load_geometry(geometry_module.DEFAULT_CACHE_FILE, geometry_module.DEFAULT_CACHE_SHA256)
    points, labels = geometry.initial_water_points(SPACING)
    if len(points) != 11625 or int(sum(labels == 1)) != 2880:
        raise ValueError("Initial particle identities must remain unchanged")
    CONTROL = load("upstream_pilot_controller", ROOT / config["controller_source"])
    for case in cases:
        CURRENT_SEED = case["seed"]
        TargetPourController(geometry, case["target_ml"], SPACING, case["policy"])
    names = tuple(dict.fromkeys((*evidence.SOURCE_NAMES, "projects/pour_policy_training_v10/range_control.py",
        *("projects/pour_policy_adaptive_learning/" + n for n in
          ("response_control.py", "cycle_control.py", "response_samples.py", "response_env.py", "cycle_env.py")),
        "projects/pour_policy_balanced40/balanced_control.py", "projects/pour_policy_balanced40/task_score.py",
        "projects/pour_policy_upstream40/run_local_pilot.py", "projects/pour_policy_upstream40/diagnostic_env.py",
        "projects/pour_policy_upstream40/upstream_control.py",
        "projects/pour_policy_upstream40/upstream_gate_control.py", config["controller_source"])))
    sources = {name: sha(ROOT / name) for name in names}
    inputs = {**geometry.INPUT_SHA256, Path(geometry.CACHE_FILE).relative_to(ROOT).as_posix(): geometry.CACHE_SHA256,
        "projects/pour_policy_training_v3/fast_path_smooth_cache.npz": sha(ROOT / "projects/pour_policy_training_v3/fast_path_smooth_cache.npz"),
        args.config.resolve().relative_to(ROOT).as_posix(): CONFIG_SHA,
        protected_path.relative_to(ROOT).as_posix(): sha(protected_path),
        engineering_plan_path.relative_to(ROOT).as_posix(): sha(engineering_plan_path)}
    guis = {n: sha(ROOT / n) for n in ("assets/robot_testtube_pour/policy/precision_v2.json",
        "assets/robot_testtube_pour/policy/target_volume_policy.json",
        "assets/robot_testtube_pour/policy/target_volume_candidate.json")}
    plan = {"kind": config["kind"], "created_at_utc": now(), "config": config,
        "config_raw_sha256": CONFIG_SHA, "collector_source": "projects/pour_policy_upstream40/run_local_pilot.py",
        "controller_source": config["controller_source"], "source_sha256": sources, "input_sha256": inputs,
        "gui_sha256": guis, "protected_file_sha256": protected,
        "spacing_m": SPACING, "particle_ml": SPACING**3 * 1e6, "total_particles": 11625,
        "source_particles": 2880, "deadline_s": 24., "post_seconds": 2.,
        "absolute_tolerance_ml": .5, "relative_tolerance": .001, "peak_all_label_spill_limit": 1,
        "solver": "unchanged_live_PBF_60Hz_pressure6_min4_graph_off", "development_only": True,
        "no_saved_liquid_replay": True, "default_gui_deployment": False}
    plan["protocol_id"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if args.dry_run:
        print(json.dumps(plan, indent=2)); return
    frozen = {**sources, **inputs, **guis, **protected}
    for name, digest in frozen.items():
        if sha(ROOT / name) != digest:
            raise ValueError("Frozen input changed before launch: " + name)
    output.mkdir(parents=True)
    lock = output / "worker.lock"
    with lock.open("x", encoding="utf8") as stream:
        json.dump({"pid": os.getpid(), "command": sys.argv, "started_at_utc": now()}, stream)
    rows, env = [], None
    try:
        write(output / "protocol.json", plan)
        write(output / "job_state.json", {"state": "starting", "pid": os.getpid(), "started_at_utc": now()})
        for mapping, folder in ((sources, "source_snapshot"), (inputs, "input_snapshot"),
                ({k: v for k, v in protected.items() if k not in sources and k not in inputs and k not in guis}, "protected_snapshot")):
            for name, digest in mapping.items():
                destination = output / folder / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
                if sha(destination) != digest: raise ValueError("Snapshot changed")
        sdk = load("upstream_sdk_setup", ROOT / "train_target_volume_policy.py")
        write(output / "versions.json", sdk.configure_sdk())
        env_module = load("upstream_diagnostic_env", HERE / "diagnostic_env.py") if config["diagnostics"] else load(
            "upstream_cycle_env", ROOT / "projects/pour_policy_adaptive_learning/cycle_env.py")
        Env = env_module.DiagnosticCycleEnv if config["diagnostics"] else env_module.CycleEnv
        extra = {"diagnostic_output_dir": output / "diagnostics", "snapshot_limit_s": 4.} if config["diagnostics"] else {}
        env = Env(geometry=geometry, control=sys.modules[__name__], spacing=SPACING, **extra)
        for case in cases:
            for name, digest in frozen.items():
                if sha(ROOT / name) != digest: raise ValueError("Runtime changed: " + name)
            CURRENT_SEED = case["seed"]
            identifier = case["case_id"]
            write(output / "job_state.json", {"state": "running", "pid": os.getpid(), "current_episode": identifier})
            write(output / "progress.json", {"state": "running", "completed": len(rows), "budget": len(cases), "current_episode": identifier})
            trace = output / "traces" / (identifier + ".steps.jsonl.gz")
            post_path = trace.with_name(identifier + ".post.jsonl.gz")
            started, wall = now(), time.perf_counter()
            print("START " + identifier, flush=True)
            result = env.run_episode(40., CURRENT_SEED, policy=case["policy"], randomize=True, record_path=trace)
            status = dict(env.last_controller.status)
            events = json.loads(json.dumps(env.last_controller.response_events, allow_nan=False))
            post = None
            if result["valid_physics"]:
                try: post = env.post_observe(post_path)
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    post = {"error": repr(error), "all_states_finite": False, "mass_array_unchanged": False,
                            "maximum_received_change_ml": None, "measurement_basis": "failed_post_not_acceptance"}
            elapsed = time.perf_counter() - wall
            peak = env.max_all_label_spilled_particles
            row = {"episode_id": identifier, "stage": "engineering", "role": case["role"], "split": "development",
                "candidate_id": identifier, "profile_key": identifier, "group_id": "seed_" + str(CURRENT_SEED),
                "target_ml": 40., "seed": CURRENT_SEED, "declared_policy": case["policy"],
                "protocol_id": plan["protocol_id"], "started_at_utc": started, "completed_at_utc": now(),
                "result": result, "status": status, "response_events": events, "post_observation": post,
                "motion_metrics": dict(env.fast_metrics), "wall_seconds": elapsed,
                "assessment": evidence.assessment(result, status, peak, post),
                "strict_assessment": samples.strict_assessment(result, status, peak, post),
                "artifacts": {p.relative_to(output).as_posix(): sha(p) for p in (trace, post_path) if p.is_file()}}
            row["physics_fingerprint"] = hashlib.sha256(json.dumps({"sources": sources,
                "inputs": inputs, "spacing": SPACING}, sort_keys=True).encode()).hexdigest()
            row["refine_assessment"] = score.assess(result, row["strict_assessment"])
            row["easy_assessment"] = score.easy_assess(result, row["strict_assessment"])
            row["response_samples"] = samples.samples_from_events(row)
            if config["diagnostics"]:
                save_start = time.perf_counter()
                row["diagnostics"] = env.finalize_diagnostics()
                row["diagnostic_write_wall_seconds"] = time.perf_counter() - save_start
                for name, digest in row["diagnostics"]["artifacts"].items():
                    path = output / "diagnostics" / name
                    if sha(path) != digest: raise ValueError("Diagnostic artifact changed")
                    row["artifacts"][path.relative_to(output).as_posix()] = digest
            write(output / "completed" / (identifier + ".json"), row)
            with (output / "episodes.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            print(json.dumps({"id": identifier, "ml": result["received_ml"], "s": result["physical_time_s"],
                "task": row["refine_assessment"]}, allow_nan=False), flush=True)
            if not row["assessment"]["valid_evidence"]: raise ValueError("Invalid evidence; preserve and stop")
        for name, digest in frozen.items():
            if sha(ROOT / name) != digest: raise ValueError("Completed source changed: " + name)
        write(output / "summary.json", {"complete": True, "development_only": True, "episodes": len(rows),
            "primary_passes": sum(r["refine_assessment"]["feasible"] for r in rows),
            "protocol_id": plan["protocol_id"], "gui_deployment": False})
        write(output / "progress.json", {"state": "complete", "completed": len(rows), "budget": len(cases)})
        write(output / "job_state.json", {"state": "complete", "pid": None, "completed_at_utc": now()})
    except BaseException as error:
        diagnostic_receipt = None
        if config["diagnostics"] and env is not None:
            try:
                diagnostic_receipt = env.finalize_diagnostics()
            except BaseException as diagnostic_error:
                diagnostic_receipt = {"finalization_error": repr(diagnostic_error)}
            finally:
                stream = getattr(env, "_diagnostic_stream", None)
                if stream is not None:
                    try: stream.close()
                    except BaseException: pass
        write(output / "failed_attempt.json", {"original_error": repr(error), "at_utc": now(),
            "completed_journal_cases": len(rows), "valid_evidence": False,
            "protocol_id": plan["protocol_id"], "diagnostics": diagnostic_receipt,
            "partial_artifacts_preserved_not_a_valid_completed_case": True})
        write(output / "job_state.json", {"state": "failed", "pid": None, "completed": len(rows), "error": repr(error), "at_utc": now()})
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
