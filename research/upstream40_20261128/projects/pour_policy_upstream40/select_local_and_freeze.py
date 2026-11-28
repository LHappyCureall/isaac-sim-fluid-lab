"""Freeze a separately bounded local engineering gate before fresh upstream40 validation.

A candidate is the first declared reserve profile that jointly passes all four
seen cases. Fresh validation may authorize the same policy, never retune it.
The different engineering and formal collectors retain separate source maps.
This draft refuses every checkpoint until the final plan and auditor are pinned.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = "projects/pour_policy_upstream40/"
PLAN_SHA256 = "95f48c1579feaa6e0ede298ea5fb361841b50aa2f6f95f68238bbd244104e6a3"
AUDITOR_SHA256 = "219f87c8b64b9e12666f6c280b73fec1fe3aff34d1173465213f224c19f4e66f"
FORMAL_RUNNER_SHA256 = "a634d09de81dfc1d07984363cba202e8080be75f3331342d0a3f058709e7b762"
LOCAL_AUDITOR_SHA256 = "922f336fa5a0e1ea658e8b9881df534cdca7c9e9ec2cd7a79f6c4e99a8298a73"
FORMAL_RUNNER = HERE + "run_local_test.py"
FORMAL_AUDITOR = HERE + "audit_local_run.py"
KIND = "upstream40_local_retract_closedloop_validation_v2"
KNOWN_SEEDS = (199308, 197304, 198304, 198403)
VALIDATION_SEEDS = (201101, 201102)
TEST_SEEDS = tuple(range(201301, 201311))
GATE_SOURCE = HERE + "upstream_local_control.py"
GATE_SHA256 = "cd9f492c739390a70197d156a7e43b82eadd849c2a2faf954a7375da1fecea72"
GATE_COLLECTOR = HERE + "run_local_pilot.py"
GATE_COLLECTOR_SHA256 = "43f2114d3a96a011a11b759ab75f9032e43bca22f3273d68c3650bcf8ec4e8b3"
POLICY_KEYS = {"enable_retry", "first_approach_tilt_deg", "retry_approach_tilt_deg", "coarse_dose_tilt_deg_s",
    "coarse_retract_tilt_deg_s", "coarse_retract_u_accel_cap", "coarse_stop_reserve_ml"}
MAPS = ("source_sha256", "input_sha256", "gui_sha256", "protected_file_sha256")
ENGINEERING_AUDITORS = {
    HERE + "audit_pilot.py": "8628f3ae97a3ad29a5da4d90c4a6ba7623c4ad1499f1fb9f2986174862e0a85f",
    HERE + "audit_gate_pilot.py": "e798f3bacca88c34d14597846a03ee5b65e1124c50c6a01ca1c3a921fc77b483"}
STAGE_ARTIFACTS = ("protocol.json", "summary.json", "job_state.json", "episodes.jsonl", "responses.jsonl", "matrix.json", "versions.json")


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON: " + value)
    return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=reject)


def inside(root, relative):
    need(isinstance(relative, str) and relative, "Named relative artifact required")
    path = (root / relative).resolve()
    need(path.is_relative_to(root.resolve()), "Artifact escaped its declared root")
    return path


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def baseline_policy():
    return {"enable_retry": True, "first_approach_tilt_deg": 87.1, "retry_approach_tilt_deg": 87.2,
        "coarse_dose_tilt_deg_s": 24.8, "coarse_retract_tilt_deg_s": None,
        "coarse_retract_u_accel_cap": 6., "coarse_stop_reserve_ml": 0.}


def profiles_for(reserve, retract=30.):
    need(finite(reserve) and 0. <= reserve <= 12., "Local reserve must be explicit within0..12mL")
    need(finite(retract) and 28. <= retract <= 31., "Local negative retract cap must be within28..31deg/s")
    candidate = {**baseline_policy(), "coarse_retract_tilt_deg_s": float(retract), "coarse_retract_u_accel_cap": 3.,
        "coarse_stop_reserve_ml": float(reserve)}
    return {"baseline": baseline_policy(), "candidate": candidate}


def actual_case(row):
    result, assessed = row["result"], row["refine_assessment"]
    amount, elapsed = result["received_ml"], result["physical_time_s"]
    peak = assessed["maximum_all_label_spilled_particles"]
    need(row["target_ml"] == result["target_ml"] == 40. and finite(amount) and finite(elapsed) and elapsed >= 0.
         and type(peak) is int and peak >= 0 and type(assessed["valid_evidence"]) is bool,
         "Actual40mL measurement, physical time and all-label spill count required")
    valid = bool(assessed["valid_evidence"] and result["valid_physics"] and result["mass_conserved"] and result["all_states_finite"])
    dose = 39.5 <= amount <= 40.5
    feasible = bool(valid and dose and assessed["full_home_within_deadline"] and elapsed <= 24.
                    and peak <= 1 and assessed["no_late_dose_change"])
    need(assessed["tolerance_ml"] == .5 and assessed["dose_passed"] is dose
         and assessed["spill_passed"] is (peak <= 1) and assessed["feasible"] is feasible,
         "Actual closed primary criterion differs; no target or spill relabelling")
    return {"episode_id": row["episode_id"], "seed": row["seed"], "role": row["role"],
        "actual_received_ml": amount, "error_ml": amount - 40., "absolute_error_ml": abs(amount - 40.),
        "physical_time_s": elapsed, "all_label_peak_spill_particles": peak,
        "valid_evidence": valid, "primary_passed": feasible, "declared_policy": row["declared_policy"],
        "local_profile_index": row.get("local_profile_index")}


def valid_baseline_comparator(row):
    assessed, result = row["strict_assessment"], row["result"]
    return bool(assessed["valid_evidence"] and result["valid_physics"]
                and result["mass_conserved"] and result["all_states_finite"])


def group_score(rows):
    """Report feasibility/time or invalid-veto/MAE/spill without changing first-pass selection."""
    need(len(rows) == 4 and {row["seed"] for row in rows} == set(KNOWN_SEEDS),
         "Every engineering group needs all four distinct seen cases")
    cases = [actual_case(row) for row in rows]
    if not all(case["valid_evidence"] for case in cases):
        return None
    if all(case["primary_passed"] for case in cases):
        return [0, sum(case["physical_time_s"] for case in cases) / 4.]
    return [1, sum(case["absolute_error_ml"] for case in cases) / 4.,
            sum(case["all_label_peak_spill_particles"] for case in cases)]


def choose_first_engineering_profile(rows):
    """Return the first complete four-case passing policy, never optimize time."""
    groups = {}
    for index, row in enumerate(rows):
        if row["role"] != "candidate" or set(row["declared_policy"]) != POLICY_KEYS:
            continue
        policy = row["declared_policy"]
        reserve = policy["coarse_stop_reserve_ml"]
        if not finite(reserve) or reserve < 0.:
            continue
        need(policy["enable_retry"] is True and policy == profiles_for(reserve, policy["coarse_retract_tilt_deg_s"])["candidate"], "Engineering candidate changed more than the declared retract/stop reserve")
        need(row["seed"] in KNOWN_SEEDS and row["split"] == "development", "Engineering selection may use only declared seen cases")
        key = json.dumps(policy, sort_keys=True, separators=(",", ":"), allow_nan=False)
        group = groups.setdefault(key, [])
        need(row["seed"] not in {r["seed"] for r in group}, "A repeated seen case cannot replace its original attempt")
        need(row["seed"] == KNOWN_SEEDS[len(group)], "Each reserve profile must start with199308 then retain the three declared seen conditions")
        if group:
            need(actual_case(group[0])["primary_passed"], "Remaining seen checks require that profile's first199308 case to pass")
        group.append(row)
        if len(group) == 4:
            need({r["seed"] for r in group} == set(KNOWN_SEEDS), "The complete four-condition gate is required")
            if all(actual_case(r)["primary_passed"] for r in group):
                return {"reserve_ml": float(reserve), "retract_tilt_deg_s": float(policy["coarse_retract_tilt_deg_s"]), "policy": dict(policy), "rows": group, "completed_at_row_index": index}
    raise ValueError("No declared profile jointly passes all four seen cases; preserve failures without fresh validation")


def validate_local_schedule(rows):
    indices = [row["local_profile_index"] for row in rows]
    need(indices and all(type(index) is int and 1 <= index <= 4 for index in indices)
         and indices == sorted(indices) and sorted(set(indices)) == list(range(1, max(indices) + 1)),
         "Every local profile index must remain in its original bounded chronological order")
    for index in sorted(set(indices)):
        group = [row for row in rows if row["local_profile_index"] == index]
        need(len(group) in (1, 4) and [row["seed"] for row in group] == list(KNOWN_SEEDS[:len(group)]),
             "A local profile must retain its first case and, if passed, all three remaining seen checks")
        if len(group) == 1:
            need(not actual_case(group[0])["primary_passed"],
                 "Do not abandon an already passing first check before its three mandatory seen checks")
        else:
            need(actual_case(group[0])["primary_passed"],
                 "Do not run remaining seen checks after a failed first check")


def make_matrix(stage, selection, selection_sha, strategy_sha=None):
    need(stage in ("validation", "test"), "Only fresh validation or test matrices are allowed")
    result = {"kind": KIND, "draft": False, "stage": stage, "experiment_plan_sha256": PLAN_SHA256,
        "profile_file": selection["profile_file"], "profiles": selection["profiles"],
        "engineering_selection_sha256": selection_sha,
        "cases": [{"case_id": f"{stage}_{role}_s{seed}", "target_ml": 40., "seed": seed,
            "split": "test" if stage == "test" else "development", "role": role,
            "candidate_id": role, "profile_key": role, "policy": dict(selection["profiles"][role])}
            for role in ("baseline", "candidate") for seed in (VALIDATION_SEEDS if stage == "validation" else TEST_SEEDS)]}
    if stage == "test":
        need(isinstance(strategy_sha, str) and len(strategy_sha) == 64, "The pre-test frozen strategy SHA is required")
        result["fixed_strategy_sha256"] = strategy_sha
    return result


def write_new(path, value):
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def import_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_maps(protocol, run, workspace, expected_counts):
    for category, count in zip(MAPS, expected_counts):
        mapping = protocol[category]
        need(len(mapping) == count, "Frozen inventory count differs: " + category)
        for name, digest in mapping.items():
            need(sha(inside(workspace, name)) == digest, "An immutable current source/input/version changed: " + name)
            folder = ("source_snapshot" if category == "source_sha256" else
                      "input_snapshot" if category == "input_sha256" else
                      "protected_snapshot" if category == "protected_file_sha256" and not any(name in protocol[k] for k in MAPS[:3]) else None)
            if folder:
                need(sha(inside(run / folder, name)) == digest, "A frozen source/input/version snapshot changed")


def inspect_engineering_run(workspace, relative):
    run = inside(workspace, relative)
    need(run.is_relative_to(workspace / "droplet_out/pour_policy_upstream40"), "Engineering run escaped its dedicated parent")
    summary, job, protocol, audit = (read(run / name) for name in ("summary.json", "job_state.json", "protocol.json", "independent_audit.json"))
    need(summary["complete"] is True and job["state"] == "complete" and job["pid"] is None
         and not (run / "worker.lock").exists(), "Every actual engineering run must be complete and exited")
    collector = protocol["collector_source"]
    local_run = collector == GATE_COLLECTOR
    gate_run = collector == HERE + "run_gate_pilot.py"
    auditor = HERE + ("audit_local_pilot.py" if local_run else "audit_gate_pilot.py" if gate_run else "audit_pilot.py")
    auditor_sha = LOCAL_AUDITOR_SHA256 if local_run else ENGINEERING_AUDITORS[auditor]
    need(sha(inside(workspace, auditor)) == auditor_sha
         and audit["complete"] is True and audit["pass"] is True and audit["kind"] == ("upstream40_local_engineering_pilot_v1" if local_run else "upstream40_engineering_pilot_v1")
         and audit["auditor_source_sha256"] == auditor_sha
         and audit["protocol_id"] == protocol["protocol_id"] == summary["protocol_id"],
         "Every engineering outcome needs its completed pinned independent physical audit")
    config = protocol["config"]
    expected_sources = 32 if local_run else 31 if gate_run else 29 if protocol["controller_source"].startswith("projects/pour_policy_balanced40/") else 30
    verify_maps(protocol, run, workspace, (expected_sources, 9 if local_run else 8, 3, 66))
    for category in MAPS:
        need(audit[category] == protocol[category], "Engineering audit inventory differs")
    hashes = audit["input_artifact_sha256"]
    need(set(hashes) == {"protocol.json", "summary.json", "job_state.json", "versions.json", "episodes.jsonl"},
         "Original engineering artifacts must remain bound")
    for name, digest in hashes.items():
        need(sha(run / name) == digest, "An audited engineering artifact changed")
    rows = [json.loads(line) for line in (run / "episodes.jsonl").read_text(encoding="utf8").splitlines() if line]
    need(len(rows) == len(config["cases"]) == summary["episodes"] == config["maximum_actual_cases"]
         and [row["episode_id"] for row in rows] == [case["case_id"] for case in config["cases"]],
         "Every declared engineering attempt and failure must remain")
    reports = {report["episode_id"]: report for report in audit["episode_reports"]}
    sidecars, artifacts = {}, {}
    for row, case in zip(rows, config["cases"]):
        need(row["stage"] == "engineering" and row["split"] == "development" and row["seed"] in KNOWN_SEEDS
             and row["seed"] == case["seed"] and row["target_ml"] == case["target_ml"] == 40.
             and row["declared_policy"] == case["policy"] and row["role"] == case["role"],
             "Engineering actual condition differs from its frozen configuration")
        need(read(run / "completed" / (row["episode_id"] + ".json")) == row,
             "Engineering completed sidecar differs from its original journal")
        sidecars[row["episode_id"]] = sha(run / "completed" / (row["episode_id"] + ".json"))
        need(reports[row["episode_id"]]["refine_assessment"] == row["refine_assessment"],
             "Engineering primary assessment differs from independent actual physics")
        actual_case(row)
        for name, digest in row["artifacts"].items():
            need(sha(inside(run, name)) == digest, "An original engineering action/post/diagnostic artifact changed")
            artifacts[name] = digest
        if local_run:
            need(protocol["source_sha256"][GATE_SOURCE] == GATE_SHA256
                 and protocol["source_sha256"][GATE_COLLECTOR] == GATE_COLLECTOR_SHA256,
                 "A selected engineering gate must use the exact final gate/collector sources")
        need(timestamp(audit["created_at_utc"]) > timestamp(row["completed_at_utc"]),
             "Engineering physical audit must follow the actual attempt")
    need({path.relative_to(run).as_posix() for path in (run / "traces").glob("*.jsonl.gz")}
         == {name for name in artifacts if name.startswith("traces/")}, "An engineering attempt was hidden or left unjournaled")
    if local_run:
        for row in rows:
            row["local_profile_index"] = config["local_profile_index"]
    return {"rows": rows, "protocol": protocol, "audit": audit,
        "record": {"run": relative, "protocol_id": protocol["protocol_id"], "audit_file": "independent_audit.json", "audit_sha256": sha(run / "independent_audit.json"),
            "auditor_source_file": auditor, "auditor_source_sha256": auditor_sha,
            "created_at_utc": audit["created_at_utc"], "input_artifact_sha256": hashes,
            "source_sha256": protocol["source_sha256"], "input_sha256": protocol["input_sha256"],
            "gui_sha256": protocol["gui_sha256"], "protected_file_sha256": protocol["protected_file_sha256"],
            "completed_sidecar_sha256": sidecars, "raw_artifact_sha256": artifacts,
            "actual_cases": [actual_case(row) for row in rows]}}


def engineering_evidence(workspace, plan):
    phase1_names, names = plan["phase1_runs"], plan["local_engineering_runs"]
    need(isinstance(phase1_names, list) and len(phase1_names) == len(set(phase1_names)) == 5,
         "The completed five-case reserve-only phase must remain separate and unchanged")
    phase1_runs = [inspect_engineering_run(workspace, name) for name in phase1_names]
    phase1_rows = [row for run in phase1_runs for row in run["rows"]]
    finalization_path = inside(workspace, plan["phase1_finalization_file"])
    phase1_audit_path = inside(workspace, plan["phase1_audit_file"])
    need(sha(finalization_path) == plan["phase1_finalization_raw_sha256"]
         and sha(phase1_audit_path) == plan["phase1_audit_raw_sha256"], "The original failed phase ledger/receipt changed")
    receipt, closed = read(finalization_path), read(phase1_audit_path)
    need(receipt["kind"] == "upstream40_finalization_v1" and receipt["outcome"] == "engineering_gate_failed"
         and receipt["actual_engineering_cases"] == len(phase1_rows) == 5 and receipt["engineering_runs"] == phase1_names
         and receipt["no_strategy"] is True and receipt["formal_cases"] == receipt["independent_test_cases"] == 0
         and closed["complete"] is True and closed["pass"] is True and closed["engineering_cases"] == 5
         and closed["engineering_gate_passed"] is False and closed["engineering_primary_passes"] == 0
         and all(not actual_case(row)["primary_passed"] for row in phase1_rows),
         "Do not convert the closed failed phase or any of its five cases into an eligible local candidate")
    need(isinstance(names, list) and names and len(names) == len(set(names)) and not set(names) & set(phase1_names),
         "The distinct new local runs must retain every attempted profile in chronological order")
    runs = [inspect_engineering_run(workspace, name) for name in names]
    rows = [row for run in runs for row in run["rows"]]
    need(len(rows) <= 16 and len(phase1_rows) + len(rows) <= 21,
         "New local16 and prior failed5 are separate; never silently expand either budget")
    need(all(run["protocol"]["collector_source"] == GATE_COLLECTOR for run in runs),
         "Only the new local32-source implementation can supply local candidates")
    need(all(timestamp(a["completed_at_utc"]) <= timestamp(b["started_at_utc"])
             for a, b in zip(phase1_rows + rows, (phase1_rows + rows)[1:])),
         "Original and local engineering evidence must keep the actual chronological order")
    validate_local_schedule(rows)
    selected = choose_first_engineering_profile(rows)
    need(selected["completed_at_row_index"] == len(rows) - 1,
         "Stop local engineering at the first all-four joint success; no later-policy selection")
    indices = [run["protocol"]["config"]["local_profile_index"] for run in runs]
    by_index = {}
    for run in runs:
        index = run["protocol"]["config"]["local_profile_index"]
        need(type(index) is int and 1 <= index <= 4, "An explicit bounded local profile index is required")
        policies = [row["declared_policy"] for row in run["rows"]]
        need(policies and all(policy == policies[0] for policy in policies), "One local configuration cannot mix policies")
        if index in by_index:
            need(by_index[index] == policies[0], "A local profile index cannot be retuned between its seen checks")
        by_index[index] = policies[0]
    need(sorted(set(indices)) == list(range(1, max(indices) + 1)) and len(by_index) <= 4,
         "Local profiles must retain all declared attempts and stay inside the separate four-profile budget")
    selected_runs = [run for run in runs if any(row in selected["rows"] for row in run["rows"])]
    source = selected_runs[0]["protocol"]["source_sha256"]
    need(len(source) == 32 and all(run["protocol"]["source_sha256"] == source for run in selected_runs),
         "Selected four-case local gate must retain one exact32-source engineering implementation")
    baseline_run = phase1_runs[0]
    need(baseline_run["protocol"]["controller_source"] == "projects/pour_policy_balanced40/balanced_control.py"
         and baseline_run["audit"]["episode_reports"][0]["known_baseline_equivalence"]["verified"] is True,
         "Original diagnostic baseline must retain its audited old-physics equivalence")
    return {"selected": selected, "records": [run["record"] for run in runs], "actual_local_cases": len(rows),
        "phase1_records": [run["record"] for run in phase1_runs], "actual_phase1_cases": 5,
        "actual_cases": 5 + len(rows), "selected_engineering_source_sha256": source,
        "phase1_finalization": {"file": plan["phase1_finalization_file"], "sha256": sha(finalization_path)},
        "phase1_independent_audit": {"file": plan["phase1_audit_file"], "sha256": sha(phase1_audit_path)},
        "original_baseline_equivalence": baseline_run["audit"]["episode_reports"][0]["known_baseline_equivalence"]}


def inspect_validation(experiment, selection, workspace):
    run = experiment / "validation"
    summary, job, protocol, matrix, audit = (read(run / name) for name in
        ("summary.json", "job_state.json", "protocol.json", "matrix.json", "audit.json"))
    need(summary["complete"] is True and summary["episodes"] == 4 and summary["stage"] == "validation"
         and job["state"] == "complete" and job["pid"] is None and not (run / "worker.lock").exists(),
         "Fresh validation requires exactly four completed cases and an exited worker")
    need(sha(inside(workspace, FORMAL_AUDITOR)) == AUDITOR_SHA256
         and audit["complete"] is True and audit["pass"] is True and audit["kind"] == KIND
         and audit["stage"] == "validation" and audit["experiment_plan_sha256"] == PLAN_SHA256
         and audit["auditor_source_sha256"] == AUDITOR_SHA256,
         "The frozen independent formal validation audit is required")
    need(set(audit["input_artifact_sha256"]) == set(STAGE_ARTIFACTS), "All seven formal evidence artifacts are required")
    for name, digest in audit["input_artifact_sha256"].items():
        need(sha(run / name) == digest, "An independently audited validation artifact changed")
    need(protocol["matrix"] == matrix and matrix == make_matrix("validation", selection, sha(experiment / "engineering_selection.json")),
         "Validation matrix changed after the pre-validation freeze")
    need(protocol["kind"] == KIND and protocol["experiment_plan_sha256"] == PLAN_SHA256
         and protocol["profiles"] == selection["profiles"], "Formal actual profiles or preregistered contract changed")
    verify_maps(protocol, run, workspace, (31, 10, 3, 66))
    for key in MAPS:
        need(protocol[key] == audit[key] == selection[key], "Formal inventories changed after engineering selection")
    rows = [json.loads(line) for line in (run / "episodes.jsonl").read_text(encoding="utf8").splitlines() if line]
    cases = {case["case_id"]: case for case in matrix["cases"]}
    need(len(rows) == len({row["episode_id"] for row in rows}) == 4 and {row["episode_id"] for row in rows} == set(cases),
         "Do not omit, repeat or replace any fresh validation condition")
    reports = {report["episode_id"]: report for report in audit["episode_reports"]}
    sidecars, artifacts = {}, {}
    for row in rows:
        case = cases[row["episode_id"]]
        need(row["stage"] == "validation" and row["split"] == "development" and row["seed"] == case["seed"]
             and row["role"] == case["role"] == row["profile_key"] == row["candidate_id"]
             and row["declared_policy"] == case["policy"] == selection["profiles"][row["role"]],
             "Fresh validation row lost its fixed paired condition")
        need(read(run / "completed" / (row["episode_id"] + ".json")) == row,
             "Formal completed sidecar differs from its original journal")
        sidecars[row["episode_id"]] = sha(run / "completed" / (row["episode_id"] + ".json"))
        report = reports[row["episode_id"]]
        need(report["refine_assessment"] == row["refine_assessment"] and report["strict_assessment"] == row["strict_assessment"],
             "Independent formal assessments differ from original measurements")
        actual_case(row)
        need(timestamp(selection["created_at_utc"]) < timestamp(row["started_at_utc"])
             < timestamp(row["completed_at_utc"]) < timestamp(audit["created_at_utc"]),
             "Validation must follow the engineering freeze and precede its physical audit")
        for name, digest in row["artifacts"].items():
            need(sha(inside(run, name)) == digest, "A formal action/post evidence artifact changed")
            artifacts[name] = digest
    need({path.relative_to(run).as_posix() for path in (run / "traces").glob("*.jsonl.gz")} == set(artifacts),
         "An extra or unjournaled formal liquid attempt exists")
    need({(row["role"], row["seed"]) for row in rows}
         == {(role, seed) for role in ("baseline", "candidate") for seed in VALIDATION_SEEDS},
         "The declared fresh validation paired seed set changed")
    need(all(valid_baseline_comparator(row) for row in rows if row["role"] == "baseline")
         and all(actual_case(row)["primary_passed"] for row in rows if row["role"] == "candidate")
         and audit["validation_gate_passed"] is True,
         "Validation requires both candidate joint passes and numerically valid baselines; no retuning or fallback")
    return {"stage": "validation", "protocol_id": protocol["protocol_id"], "audit_sha256": sha(run / "audit.json"),
        "auditor_source_sha256": AUDITOR_SHA256, "input_artifact_sha256": audit["input_artifact_sha256"],
        "completed_sidecar_sha256": sidecars, "raw_artifact_sha256": artifacts,
        "created_at_utc": audit["created_at_utc"], "actual_cases": [actual_case(row) for row in rows]}


def freeze(experiment, phase, workspace=ROOT):
    need(all(isinstance(value, str) and len(value) == 64 for value in
             (PLAN_SHA256, AUDITOR_SHA256, FORMAL_RUNNER_SHA256, LOCAL_AUDITOR_SHA256)),
         "Formal plan, reviewed formal collector and independent auditor are not frozen; no models may be written")
    experiment, workspace = Path(experiment).resolve(), Path(workspace).resolve()
    need(experiment.is_relative_to(workspace / "droplet_out/pour_policy_upstream40")
         and experiment.parent != workspace / "droplet_out" and phase in ("selection", "strategy"),
         "Use an explicit named upstream40 formal experiment and freeze phase")
    outputs = ("engineering_selection.json", "validation_matrix.json") if phase == "selection" else ("fixed_strategy.json", "test_matrix.json")
    need(not (experiment / "test").exists() and not any((experiment / name).exists() for name in outputs),
         "A freeze must precede tests and never overwrite an output")
    if phase == "selection":
        need(not (experiment / "validation").exists(), "Choose the fixed engineering profile before any validation directory")
    plan_file = inside(workspace, HERE + "experiment_plan_002.json")
    need(sha(plan_file) == PLAN_SHA256 and sha(inside(workspace, FORMAL_RUNNER)) == FORMAL_RUNNER_SHA256
         and sha(inside(workspace, FORMAL_AUDITOR)) == AUDITOR_SHA256,
         "The final preregistered plan, formal collector or reviewed formal auditor changed")
    plan = read(plan_file)
    need(plan["kind"] == "upstream40_local_preregistration_v1" and plan["draft"] is False
         and plan["target_ml"] == 40. and plan["maximum_actual_cases"] == 24 and plan["maximum_engineering_cases"] == 21
         and plan["maximum_local_engineering_cases"] == 16 and plan["initial_engineering_cases"] == 5,
         "Formal24, closed phase1 five and new local16 are distinct fixed budgets")
    fresh_path = inside(workspace, plan["fresh_seed_scan_file"])
    need(sha(fresh_path) == plan["fresh_seed_scan_raw_sha256"], "The predeclared fresh-condition scan changed")
    fresh = read(fresh_path)
    need(fresh["planned_validation_seeds"] == list(VALIDATION_SEEDS)
         and fresh["planned_test_seeds"] == list(TEST_SEEDS) and fresh["collisions"] == [],
         "Fresh validation/test conditions were reused or changed")
    engineering = engineering_evidence(workspace, plan)
    need(engineering["actual_cases"] == plan["actual_engineering_cases_before_formal"]
         and engineering["actual_local_cases"] == plan["actual_local_engineering_cases_before_formal"],
         "The actual separate engineering count differs from the completed preregistration")
    selected = engineering["selected"]
    profiles = profiles_for(selected["reserve_ml"], selected["retract_tilt_deg_s"])
    profile_file = inside(workspace, plan["profile_file"])
    profile = read(profile_file)
    need(profile["kind"] == "upstream40_local_explicit_profiles_v1" and profile["profiles"] == profiles
         and sha(profile_file) == plan["profile_raw_sha256"], "Static formal profiles differ from the first all-four engineering success")
    runner = import_module("upstream40_local_frozen_formal_inventory", inside(workspace, FORMAL_RUNNER))
    inventories = runner.formal_inventory(profile_file)
    need(tuple(len(inventories[key]) for key in MAPS) == (31, 10, 3, 66), "Formal inventory must remain31/10/3/66")
    selected_sources = engineering["selected_engineering_source_sha256"]
    common_sources = set(selected_sources) & set(inventories["source_sha256"])
    need(len(common_sources) == 29 and all(selected_sources[name] == inventories["source_sha256"][name] for name in common_sources),
         "Engineering and formal collectors must bind their genuine distinct implementations and shared29 sources")
    need(inventories["source_sha256"][GATE_SOURCE] == GATE_SHA256,
         "Formal candidate must use the exact successfully measured gate source")
    common = {"task_kind": "fixed40ml_absolute05ml_24s_onegrain_v1", "experiment_plan_sha256": PLAN_SHA256,
        "profile_file": profile_file.relative_to(workspace).as_posix(), "profile_id": profile["profile_id"],
        "profile_raw_sha256": sha(profile_file), "profiles": profiles, "selected_profile_key": "candidate",
        "fresh_seed_scan_file": plan["fresh_seed_scan_file"], "fresh_seed_scan_raw_sha256": plan["fresh_seed_scan_raw_sha256"],
        "engineering_plan_file": plan["engineering_plan_file"], "engineering_plan_raw_sha256": plan["engineering_plan_raw_sha256"],
        "selected_coarse_stop_reserve_ml": selected["reserve_ml"],
        "selected_coarse_retract_tilt_deg_s": selected["retract_tilt_deg_s"], "first_approach_tilt_deg": 87.1,
        "retry_approach_tilt_deg": 87.2, "coarse_dose_tilt_deg_s": 24.8,
        "local_engineering_proof": engineering["records"], "actual_engineering_cases": engineering["actual_cases"],
        "phase1_engineering_proof": engineering["phase1_records"], "actual_phase1_cases": 5,
        "actual_local_engineering_cases": engineering["actual_local_cases"],
        "phase1_finalization": engineering["phase1_finalization"], "phase1_independent_audit": engineering["phase1_independent_audit"],
        "selected_engineering_source_sha256": selected_sources,
        "original_baseline_equivalence": engineering["original_baseline_equivalence"],
        "selected_engineering_cases": [actual_case(row) for row in selected["rows"]],
        "selected_first_all_four_seen_success_not_fastest_posthoc_profile": True,
        "engineering_cases_are_separate_from_formal24": True,
        "baseline_comparator_does_not_require_task_success": True,
        "candidate_requires_all_joint_primary": True,
        "selector_source_sha256": sha(__file__), "formal_auditor_source_sha256": AUDITOR_SHA256,
        "formal_collector_source_sha256": FORMAL_RUNNER_SHA256,
        "test_used_for_selection": False, "default_gui_deployment": False,
        "all_continuous_goals_guaranteed": False, **inventories}
    if phase == "selection":
        created = datetime.now(timezone.utc).isoformat()
        need(all(timestamp(created) > timestamp(record["created_at_utc"]) for record in engineering["records"]),
             "Selection must follow all actual completed engineering audits")
        selection = {"kind": "upstream40_local_engineering_selection_v1", "created_at_utc": created,
            "engineering_gate_passed": True, "validation_used_for_selection": False,
            "validation_may_gate_but_not_retune_or_fallback": True, **common}
        experiment.mkdir(parents=True, exist_ok=True)
        write_new(experiment / outputs[0], selection)
        write_new(experiment / outputs[1], make_matrix("validation", selection, sha(experiment / outputs[0])))
        return {"phase": phase, "selected_coarse_stop_reserve_ml": selected["reserve_ml"],
            "selected_coarse_retract_tilt_deg_s": selected["retract_tilt_deg_s"],
            "engineering_selection_sha256": sha(experiment / outputs[0])}
    selection_file = experiment / "engineering_selection.json"
    selection = read(selection_file)
    need(selection["kind"] == "upstream40_local_engineering_selection_v1" and selection["engineering_gate_passed"] is True
         and selection["validation_used_for_selection"] is False and all(selection[key] == value for key, value in common.items()),
         "The pre-validation engineering choice was retuned or its authentic evidence changed")
    validation = inspect_validation(experiment, selection, workspace)
    created = datetime.now(timezone.utc).isoformat()
    need(timestamp(created) > timestamp(validation["created_at_utc"]), "Final strategy must follow the completed independent validation audit")
    strategy = {"kind": "upstream40_local_frozen_strategy_v1", "created_at_utc": created, **common,
        "engineering_selection_sha256": sha(selection_file), "validation_gate_passed": True,
        "validation_proof": validation, "candidate_not_retuned_or_replaced_by_validation": True,
        "engineering_selection": {"file": "engineering_selection.json", "sha256": sha(selection_file),
            "created_at_utc": selection["created_at_utc"]}}
    write_new(experiment / outputs[0], strategy)
    write_new(experiment / outputs[1], make_matrix("test", selection, sha(selection_file), sha(experiment / outputs[0])))
    return {"phase": phase, "selected_coarse_stop_reserve_ml": selected["reserve_ml"],
        "selected_coarse_retract_tilt_deg_s": selected["retract_tilt_deg_s"],
        "fixed_strategy_sha256": sha(experiment / outputs[0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("selection", "strategy"), required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.experiment, args.phase), indent=2))
