"""Append only a finalized, independently audited upstream40 study.

The public report is an explicit publication request. Until it exists this
module leaves the previous321 mapped targets untouched. Once requested, every
audit/tool/figure/model gate must pass before prepare returns any new bytes.
No SDK, third-party assets, particle caches, private trajectories or videos are
copied. Original source SHA and already reviewed portable SHA stay separate.
"""

import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path

HERE = "projects/pour_policy_upstream40/"
RUN = "droplet_out/pour_policy_upstream40/upstream40_001"
PUBLIC = "research/upstream40_20261128/"
REPORT = "results/upstream40_20261128.json"
PLOTS = RUN + "/plots_001"
PLOT_PUBLIC = "results/upstream40_20261128/upstream40_results.png"
AUDIT_FILE = "overall_audit.json"
AUDIT_KIND = "upstream40_combined_retract_stop_study_v1"
NEW_RUNTIME_ALLOWED = tuple(HERE + name for name in (
    "upstream_control.py", "upstream_gate_control.py", "upstream_local_control.py",
    "run_pilot.py", "run_gate_pilot.py", "run_local_pilot.py", "diagnostic_env.py",
    "run_local_test.py", "task_score_local.py"))
METADATA_ALLOWED = tuple(HERE + name for name in (
    "diagnostic_config_001.json", "gentle30_config_001.json", "gate6_config_001.json",
    "gate8_config_001.json", "gate10_config_001.json", "local29r8_config_001.json",
    "local29r8_seen_config_001.json", "engineering_plan_001.json", "engineering_plan_002.json",
    "experiment_plan_002.json", "profiles_002.json", "proposed_protection.json", "fresh_seed_scan_002.json"))
# Only final tools that were actually used may be pinned and published. None
# deliberately blocks a requested publication while physical work is unfinished.
REVIEWED_TOOLS = {HERE + name: value for name, value in {
    "audit_pilot.py": "8628f3ae97a3ad29a5da4d90c4a6ba7623c4ad1499f1fb9f2986174862e0a85f",
    "audit_gate_pilot.py": "e798f3bacca88c34d14597846a03ee5b65e1124c50c6a01ca1c3a921fc77b483",
    "audit_local_pilot.py": "922f336fa5a0e1ea658e8b9881df534cdca7c9e9ec2cd7a79f6c4e99a8298a73",
    "audit_engineering_phase1.py": "154db8486f1aa523c9bb84e29029b44c17e36c8272d23896183a508668ccbfa3",
    "audit_local_run.py": "219f87c8b64b9e12666f6c280b73fec1fe3aff34d1173465213f224c19f4e66f",
    "audit_upstream_experiment.py": "81ed3de64ccd11914270efb1698b5992de06d8f878f4e54d2c5f0bfe9d490a92",
    "curate_upstream_results.py": "c5215accae50550b01e27cd032b7722adff57cb77fbd5e6a36f086a21381ee08",
    "plot_upstream_results.py": "6372e2754591f11d594f9a659bf28c68812207e43c3118fbe3b63e646e4ceffd",
    "test_upstream_control.py": "ff6cb3e242b3502ec41500c498c7726ce3b30f520c8197f2355b7e8ed969af80",
    "test_upstream_gate_control.py": "40c34a0ebfeb123daa6f120bb3a2e62897f2d8259986a6d6c2bbf077a9eec5c0",
    "test_upstream_local_control.py": "acbd4dd910bdd6f5cf1abe390db60cfcc542df36447b352f807a1c1b67d67e4f",
    "test_diagnostic_env.py": "1186d5d4e6bdd6ab362d7659788474a7479df6439d40b70f169a07275ea308a1",
    "test_audit_gate_pilot.py": "56df5d1138743667211f5ee2166278b7e2652d10b508af0d221d159b1814ad7d",
    "test_audit_local_pilot.py": "19ffc8d7eded17a5479470c4dfa531b9967e691de388c94259ad51a9e3928f07",
    "test_audit_upstream_experiment.py": "3c1cb6bbe2ed9f5de66910924305b486015cef77ebfc3ac94f1b9b0e2658dd74",
    "test_curate_upstream_results.py": "fb6b98e8aae1decfdf79a41f3150110d2a29fe59e44119581c0cd389ef1edec6"}.items()}
OPTIONAL_REVIEWED_TOOLS = {HERE + name: value for name, value in {
    "select_local_and_freeze.py": "9e3b254d007fab82b079fc29c04ce9f579652e09177adea1fd02d4f5dd3a3cdf",
    "test_select_local_and_freeze.py": "d6e3c12d76c8a4bb84d4024275297c7f09bb6bb1ed2f111ae3f43098b6aa5684",
    "test_run_local_test.py": "c70958e69870baceff5041ad8a17f567ac153d7712d5a21cf59b133ce9da2165",
    "test_audit_local_run.py": "0213aa7c49d8b771eeaf735c3704069b04a5f6849e4067b13f9dcf6d30195ece"}.items()}
OLD_REPORTS = ("retry20", "retry3040", "first40", "coarse40", "balanced40")
ATTRIBUTES = ("# Preserve original source, configuration, checkpoint and report bytes.\n"
    "* -text whitespace=blank-at-eol,-blank-at-eof,space-before-tab,cr-at-eol\n"
    ".gitattributes text eol=lf\nREADME.md text eol=lf\nsource_manifest.json text eol=lf\n")
README = ("# Upstream40: real coarse-stop and retraction study\n\n"
    "This archive contains only sources, bounded configurations, small frozen checkpoints when actually "
    "created, and the selected final record. It is finite engineering calibration and frozen feedback "
    "evaluation, not CEM, PPO or a trained neural policy. See ../../results/upstream40_20261128.json.\n\n"
    "Original failed diagnostic, gentle-retract and reserve-only attempts remain separate from a new "
    "local retraction/reserve phase and any actually completed fresh validation or tests. An integrity "
    "audit pass is not task success. Unrun phases and unused CPU-only configurations are not results.\n\n"
    "Actual target40mL, primary +/-0.5mL, peak all-label spill at most one grain,24 raw physical seconds "
    "through original-home return and12 quiet frames are unchanged. An additional2 seconds can only "
    "reject late water. Original +/-0.1%(0.04mL) remains a separate criterion. The declared reserve "
    "adjusts coarse stopping only; it does not relabel measurements, change particle mass, zero fluid "
    "velocity or alter acceptance. Requested coarse tilt rate is distinct from measured physical rate.\n\n"
    "Common V12 dependencies and unchanged balanced40 ancestry are referenced at their existing "
    "reviewed public paths. Reconstruct the original relative project hierarchy across archives with "
    "licensed SDK/robot resources and newly prepared local geometry caches, then start a new protocol. "
    "This archive alone is not turnkey, and portable derivatives cannot resume the private original logs. "
    "Only the previous reviewed robot path conversion is reused; original and portable hashes differ "
    "explicitly where applicable. No SDK, third-party model,NPZ, raw trajectory,private log or video is distributed.\n\n"
    "Kinematic pregrasp and privileged particle-mass truth are not contact-grasp, wrist-force, real-scale "
    "or hardware validation. This fixed40mL study does not guarantee arbitrary20--40mL and never replaces a GUI default.\n")


def need(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON: " + value)
    return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=reject)


def inside(root, relative):
    need(isinstance(relative, str) and relative, "A named relative artifact is required")
    path = (Path(root) / relative).resolve()
    need(path.is_relative_to(Path(root).resolve()), "Publication artifact escaped its root")
    return path


def load(root, relative, name):
    spec = importlib.util.spec_from_file_location(name, inside(root, relative))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same_summary(left, right):
    ignored = {"record_created_at_utc", "publication", "plots"}
    clean = lambda value: json.loads(json.dumps({key: val for key, val in value.items() if key not in ignored}, allow_nan=False))
    return clean(left) == clean(right)


def ready_tools(stages):
    tools = dict(REVIEWED_TOOLS)
    if stages:
        tools.update(OPTIONAL_REVIEWED_TOOLS)
    need(all(isinstance(value, str) and len(value) == 64 for value in tools.values()),
         "Final actually used upstream40 posthoc source pins are not frozen")
    return tools


def public_requested(project):
    return (Path(project) / REPORT).is_file()


def gate(workspace, project):
    audit_path = workspace / RUN / AUDIT_FILE
    audit = read(audit_path)
    need(audit.get("complete") is True and audit.get("pass") is True and audit.get("kind") == AUDIT_KIND,
         "A finalized independent combined upstream40 audit is required before publishing")
    counts = audit["actual_case_counts"]
    stages = tuple(stage for stage in ("validation", "test") if counts[stage])
    need(stages in ((), ("validation",), ("validation", "test")), "Only actual formal0/4/24 phases may publish")
    tools = ready_tools(stages)
    for name, expected in tools.items():
        need(digest(inside(workspace, name).read_bytes()) == expected, "A reviewed final tool changed: " + name)
    auditor = HERE + "audit_upstream_experiment.py"
    need(audit["auditor_source_file"] == auditor and audit["auditor_source_sha256"] == tools[auditor],
         "The combined independent auditor source differs")
    base = load(project, "tools/adaptive_response_bundle.py", "upstream40_publication_base")
    curator = load(workspace, HERE + "curate_upstream_results.py", "upstream40_final_curator")
    selected = read(project / REPORT)
    need(same_summary(selected, curator.build_summary(workspace / RUN, audit_path, digest(audit_path.read_bytes()))),
         "The public summary differs from actual audited engineering/formal cases")
    need({entry["run_label"] for entry in selected["run_provenance"]}
         == {Path(entry["run"]).name for entry in audit["runs"]}, "An actual run was omitted from public provenance")
    for record in audit["runs"]:
        proof = next(entry for entry in selected["run_provenance"] if entry["run_label"] == Path(record["run"]).name)
        need(proof["phase"] == record["stage"] and proof["audit_sha256"] == record["audit_sha256"]
             and all(proof[key] == record[key] for key in ("protocol_id", "source_sha256", "input_sha256", "gui_sha256",
                 "protected_file_sha256", "input_artifact_sha256")), "The public all-run provenance differs from the independent ledger")
    need({name: value["sha256"] for name, value in selected["models"].items()} == audit["model_sha256"],
         "A small frozen checkpoint was dropped, added or rebound")
    base.private_paths((project / REPORT).read_bytes())
    return audit, selected, stages, tools, base


def old_bindings(protected, prior_prepared, project):
    """Reuse reviewed old raw/portable bindings rather than copying dependencies."""
    prior = dict(prior_prepared)
    for name in OLD_REPORTS:
        relative = "results/" + name + "_20261128.json"
        original = "projects/isaac-sim-fluid-lab/" + relative
        need(original in protected, "The prior selected reports must stay protected")
        raw = (project / relative).read_bytes()
        need(digest(raw) == protected[original], "A prior selected report changed")
        prior[relative] = raw
    manifests = []
    for name, raw in prior.items():
        if name.endswith("source_manifest.json"):
            value = json.loads(raw)
            manifests.append((name, digest(raw), value.get("files", []) + value.get("shared_source_bindings", [])))
    output = []
    for original, expected in sorted(protected.items()):
        direct = original.removeprefix("projects/isaac-sim-fluid-lab/")
        if direct in prior and digest(prior[direct]) == expected:
            output.append({"original_file": original, "original_sha256": expected, "published_file": direct,
                "published_sha256": expected, "transform": "existing_raw_public_bytes", "source_manifest_file": None})
            continue
        matches = [(name, raw_sha, entry) for name, raw_sha, entries in manifests for entry in entries
            if entry.get("original_file") == original and entry.get("original_sha256") == expected
            and entry.get("published_file") in prior and digest(prior[entry["published_file"]]) == entry["published_sha256"]]
        if matches:
            name, raw_sha, entry = sorted(matches, key=lambda item: (item[0], item[2]["published_file"]))[0]
            output.append({"original_file": original, "original_sha256": expected, "published_file": entry["published_file"],
                "published_sha256": entry["published_sha256"], "transform": entry["transform"],
                "source_manifest_file": name, "source_manifest_sha256": raw_sha})
            continue
        identical = sorted(name for name, raw in prior.items() if digest(raw) == expected)
        need(identical, "An earlier version lacks an existing reviewed public binding: " + original)
        output.append({"original_file": original, "original_sha256": expected, "published_file": identical[0],
            "published_sha256": expected, "transform": "existing_raw_public_bytes", "source_manifest_file": None})
    need(len(output) == len(protected) == 66, "Exactly66 earlier-version bindings are required")
    return output


def verify_binding(project, entry):
    need(digest(inside(project, entry["published_file"]).read_bytes()) == entry["published_sha256"],
         "An existing reviewed public dependency changed")
    if entry.get("source_manifest_file") is None:
        need(entry["original_sha256"] == entry["published_sha256"], "Unexplained public derivative")
    else:
        manifest_path = inside(project, entry["source_manifest_file"])
        need(digest(manifest_path.read_bytes()) == entry["source_manifest_sha256"], "An old provenance manifest changed")
        data = read(manifest_path)
        need(any(all(candidate.get(key) == entry[key] for key in
            ("original_file", "original_sha256", "published_file", "published_sha256", "transform"))
            for candidate in data.get("files", []) + data.get("shared_source_bindings", [])),
            "Original/portable ancestry was rebound")


def audited_protocols(workspace, audit, stages):
    records = []
    for entry in audit["runs"]:
        run = inside(workspace, entry["run"])
        need(run.is_relative_to(workspace / "droplet_out/pour_policy_upstream40"), "Actual source escaped this study")
        phase = entry["stage"]
        formal = phase in ("validation", "test")
        hashes = entry["input_artifact_sha256"]
        expected = {"protocol.json", "summary.json", "job_state.json", "episodes.jsonl", "versions.json"}
        if formal:
            expected |= {"responses.jsonl", "matrix.json"}
        need(set(hashes) == expected, "Each actual run needs all of its independently audited top artifacts")
        for name, expected in hashes.items():
            need(digest((run / name).read_bytes()) == expected, "An audited actual artifact changed")
        protocol, summary, job = (read(run / name) for name in ("protocol.json", "summary.json", "job_state.json"))
        need(summary["complete"] is True and job["state"] == "complete" and job["pid"] is None
             and not (run / "worker.lock").exists(), "An actual run is not finalized")
        audit_name = entry.get("audit_file", "audit.json" if formal else "independent_audit.json")
        need(digest(inside(run, audit_name).read_bytes()) == entry["audit_sha256"], "An original run audit changed")
        if formal:
            need(phase in stages and summary["episodes"] == (4 if phase == "validation" else 20),
                 "An actual formal phase has an undeclared count")
        records.append({"label": run.name, "run": run, "protocol": protocol, "phase": phase})
    need(records and len({record["label"] for record in records}) == len(records), "Every actual run needs a unique public label")
    return records


def independent_case_check(row):
    goal, amount, elapsed = row["target_ml"], row["received_ml"], row["physical_action_seconds"]
    need(goal == 40. and all(type(value) in (int, float) and math.isfinite(value)
         for value in (amount, elapsed, row["error_ml"], row["absolute_error_ml"])), "Finite actual40mL measurements required")
    need(abs(row["error_ml"] - (amount - goal)) <= 1e-9
         and abs(row["absolute_error_ml"] - abs(amount - goal)) <= 1e-9, "Actual error was relabelled")
    peak = row["peak_all_label_spill_particles"]
    need(type(peak) is int and peak >= 0, "Explicit all-label peak spill count required")
    flags = ("valid_evidence", "mass_conserved", "all_states_finite", "full_home_within_deadline", "no_late_dose_change",
             "refine_feasible", "easy_feasible", "original_strict_feasible")
    need(all(type(row[key]) is bool for key in flags), "Task and numerical validity must remain explicit")
    safe = bool(row["valid_evidence"] and row["mass_conserved"] and row["all_states_finite"]
        and row["full_home_within_deadline"] and elapsed <= 24. and peak <= 1 and row["no_late_dose_change"])
    need(row["refine_feasible"] is bool(safe and 39.5 <= amount <= 40.5)
         and row["easy_feasible"] is bool(safe and 39. <= amount <= 41.)
         and row["original_strict_feasible"] is bool(safe and 39.96 <= amount <= 40.04),
         "Closed primary/easy/original-strict criteria changed")
    need(row["compute_wall_seconds_including_post"] > 0. and row["action_compute_wall_seconds"] > 0.,
         "Actual compute timing must be retained")
    policy = row["declared_policy"]
    fixed = {"enable_retry": True, "first_approach_tilt_deg": 87.1,
             "retry_approach_tilt_deg": 87.2, "coarse_dose_tilt_deg_s": 24.8}
    need(all(policy.get(key) == value for key, value in fixed.items()) and policy["enable_retry"] is True,
         "An actual first/retry/coarse setting or retry mode changed")
    extra = set(policy) - set(fixed)
    need(extra in (set(), {"coarse_retract_tilt_deg_s", "coarse_retract_u_accel_cap"},
        {"coarse_retract_tilt_deg_s", "coarse_retract_u_accel_cap", "coarse_stop_reserve_ml"}),
        "An undeclared controller parameter appeared")
    if extra:
        cap, acceleration = policy["coarse_retract_tilt_deg_s"], policy["coarse_retract_u_accel_cap"]
        reserve = policy.get("coarse_stop_reserve_ml", 0.)
        finite = lambda value: type(value) in (int, float) and math.isfinite(value)
        need(finite(reserve) and 0. <= reserve <= 12., "An actual reserve left its declared range")
        if cap is None:
            need(acceleration == 6. and reserve == 0., "Legacy comparison was changed")
        else:
            need(finite(cap) and 28. <= cap <= 31. and acceleration == 3.,
                 "Local retraction/acceleration left its declared physical range")


def independent_summary_check(selected):
    cases = selected["cases"]
    counts = {phase: sum(row["phase"] == phase for row in cases) for phase in
        ("engineering_phase1", "engineering_local", "validation", "test")}
    need(counts == selected["actual_case_counts"] and counts["engineering_phase1"] == 5
         and 0 <= counts["engineering_local"] <= 16 and counts["validation"] in (0, 4)
         and counts["test"] in (0, 20) and (not counts["test"] or counts["validation"] == 4),
         "Actual separate phase counts were altered, omitted or invented")
    need(selected["actual_engineering_cases"] == counts["engineering_phase1"] + counts["engineering_local"]
         and selected["actual_formal_cases"] == counts["validation"] + counts["test"],
         "Engineering attempts were presented as independent formal conditions")
    stages = [stage for stage in ("validation", "test") if counts[stage]]
    need(selected["actual_formal_stages"] == stages, "Unrun formal phases appeared")
    need(len(cases) == sum(counts.values()) == len({(row["run_label"], row["episode_id"]) for row in cases}),
         "An actual attempt was duplicated, dropped or assigned an unknown phase")
    for row in cases:
        independent_case_check(row)
        if row["phase"].startswith("engineering"):
            need(row["seed"] in (199308, 197304, 198304, 198403), "Fresh conditions were used as development data")
    for stage in stages:
        group = [row for row in cases if row["phase"] == stage]
        seeds = (201101, 201102) if stage == "validation" else tuple(range(201301, 201311))
        need(len(group) == 2 * len(seeds) and {(row["seed"], row["role"]) for row in group}
             == {(seed, role) for seed in seeds for role in ("baseline", "candidate")},
             "Every fresh paired condition must remain")
        for role in ("baseline", "candidate"):
            policies = {json.dumps(row["declared_policy"], sort_keys=True) for row in group if row["role"] == role}
            need(len(policies) == 1, "A formal profile was retuned per condition")
    pairs = selected["test_pairs"]
    need(len(pairs) == counts["test"] // 2 and {pair["seed"] for pair in pairs}
         == {row["seed"] for row in cases if row["phase"] == "test"}, "Test pairs were hidden or invented")
    for pair in pairs:
        for role in ("baseline", "candidate"):
            need(pair[role] == next(row for row in cases if row["phase"] == "test" and row["seed"] == pair["seed"] and row["role"] == role),
                 "An actual pair was substituted")
        base, candidate = pair["baseline"], pair["candidate"]
        need(abs(pair["candidate_minus_baseline_absolute_error_ml"] - (candidate["absolute_error_ml"] - base["absolute_error_ml"])) <= 1e-9
             and abs(pair["candidate_minus_baseline_physical_seconds"] - (candidate["physical_action_seconds"] - base["physical_action_seconds"])) <= 1e-9
             and pair["candidate_minus_baseline_peak_spill_particles"] == candidate["peak_all_label_spill_particles"] - base["peak_all_label_spill_particles"],
             "A paired dose/time/spill difference changed")
    need(selected["test_used_for_selection"] is False and selected["default_gui_deployment"] is False
         and selected["all_continuous_goals_guaranteed"] is False and selected["all_failures_retained"] is True,
         "An unsupported test-selection, omitted-failure or deployment claim appeared")
    need(selected["old20_and30_versions_unchanged"] is True and selected["physical_integrity_passed"] is True,
         "An earlier task or physical-integrity result changed")
    need(selected["task"] == {"target_ml": 40., "absolute_tolerance_ml": .5, "deadline_physical_seconds": 24.,
         "home_quiet_frames": 12, "maximum_peak_all_label_spill_particles": 1, "post_physical_seconds": 2.}
         and selected["particle_volume_ml"] == .019683 and selected["particle_count"] == 11625
         and selected["source_particle_count"] == 2880, "Particle truth, time, home or acceptance changed")
    for phase, role_groups in selected["groups"].items():
        need(phase in counts and set(role_groups) == {"baseline", "candidate"}, "A reported stage or role changed")
        for role, reported in role_groups.items():
            rows = [row for row in cases if row["phase"] == phase and row["role"] == role]
            if not rows:
                need(reported is None, "An empty group acquired invented metrics")
                continue
            n = len(rows)
            metrics = {"cases": n, "joint_passes": sum(row["refine_feasible"] for row in rows),
                "dose_passes": sum(39.5 <= row["received_ml"] <= 40.5 for row in rows),
                "original_strict_joint_passes": sum(row["original_strict_feasible"] for row in rows),
                "mae_ml": sum(row["absolute_error_ml"] for row in rows) / n,
                "worst_absolute_error_ml": max(row["absolute_error_ml"] for row in rows),
                "mean_signed_error_ml": sum(row["error_ml"] for row in rows) / n,
                "minimum_received_ml": min(row["received_ml"] for row in rows),
                "maximum_received_ml": max(row["received_ml"] for row in rows),
                "mean_physical_action_seconds": sum(row["physical_action_seconds"] for row in rows) / n,
                "maximum_physical_action_seconds": max(row["physical_action_seconds"] for row in rows),
                "mean_action_compute_wall_seconds": sum(row["action_compute_wall_seconds"] for row in rows) / n,
                "mean_compute_wall_seconds_including_post": sum(row["compute_wall_seconds_including_post"] for row in rows) / n,
                "maximum_peak_all_label_spill_particles": max(row["peak_all_label_spill_particles"] for row in rows)}
            need(set(reported) == set(metrics) and all(type(reported[key]) in (int, float)
                 and math.isfinite(reported[key]) and abs(reported[key] - value) <= 1e-9 for key, value in metrics.items()),
                 "Reported actual group pass/error/physical/wall metrics differ from all cases")
    need(set(selected["groups"]) == set(counts), "A phase was hidden from actual group metrics")
    proof = selected["run_provenance"]
    need(len(proof) == len({entry["run_label"] for entry in proof})
         and {entry["run_label"] for entry in proof} == {row["run_label"] for row in cases}
         and selected["engineering_runs"] == [entry for entry in proof if entry["phase"].startswith("engineering")],
         "All-run provenance and engineering-only records were conflated")
    need(selected["stage_artifact_sha256"] == {entry["phase"]: entry["input_artifact_sha256"] for entry in proof
         if entry["phase"] in ("validation", "test")}, "Formal artifact bindings changed")


def utc(value):
    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    need(value.tzinfo is not None, "A freeze/reset needs an explicit timezone")
    return value.astimezone(timezone.utc)


def model_timelines(workspace, audit, selected, stages):
    output = []
    for stage in stages:
        name = "engineering_selection.json" if stage == "validation" else "fixed_strategy.json"
        expected_kind = "upstream40_local_engineering_selection_v1" if stage == "validation" else "upstream40_local_frozen_strategy_v1"
        raw = (workspace / RUN / name).read_bytes()
        value = json.loads(raw)
        need(digest(raw) == selected["models"][name]["sha256"] == audit["model_sha256"][name]
             and value["kind"] == expected_kind and value["test_used_for_selection"] is False,
             "The actual small frozen strategy changed or was selected from test")
        record = next(entry for entry in audit["runs"] if entry["stage"] == stage)
        resets = [report["actual_reset_started_utc"] for report in record["episode_reports"]]
        need(len(resets) == (4 if stage == "validation" else 20)
             and all(utc(value["created_at_utc"]) < utc(reset) for reset in resets), "A frozen strategy did not precede every actual reset")
        cases = [row for row in selected["cases"] if row["phase"] == stage]
        need(all(row["declared_policy"] == value["profiles"][row["role"]] for row in cases),
             "A formal case differs from its pre-reset frozen profile")
        output.append({"stage": stage, "checkpoint_file": name, "checkpoint_sha256": digest(raw),
            "created_at_utc": value["created_at_utc"], "actual_reset_count": len(resets),
            "earliest_actual_reset_utc": min(resets, key=utc), "latest_actual_reset_utc": max(resets, key=utc),
            "freeze_precedes_every_actual_reset": True})
    return output


def prepare(workspace, project, prior_prepared):
    workspace, project = Path(workspace).resolve(), Path(project).resolve()
    if not public_requested(project):
        need(not (project / PUBLIC).exists(), "An archive without its selected report must be reviewed")
        return []
    audit, selected, stages, tools, base = gate(workspace, project)
    timelines = model_timelines(workspace, audit, selected, stages)
    prior = dict(prior_prepared)
    need(len(prior) >= 321 and all(inside(project, name).is_file() and inside(project, name).read_bytes() == raw
         for name, raw in prior.items()), "Review previous mapped changes before appending the upstream archive")
    records = audited_protocols(workspace, audit, stages)
    sources, locations, metadata = {}, {}, {}
    protected = records[0]["protocol"]["protected_file_sha256"]
    for record in records:
        protocol, run = record["protocol"], record["run"]
        need(protocol["protected_file_sha256"] == protected and len(protected) == 66, "Old66 bindings changed between phases")
        for name, expected in protocol["source_sha256"].items():
            need(name not in sources or sources[name] == expected, "A source path changed across frozen runs")
            raw = inside(run / "source_snapshot", name).read_bytes()
            need(digest(raw) == digest(inside(workspace, name).read_bytes()) == expected, "A frozen/current actual source changed")
            sources[name], locations[name] = expected, inside(run / "source_snapshot", name)
        for name, expected in protocol["input_sha256"].items():
            need(digest(inside(run / "input_snapshot", name).read_bytes()) == expected, "A frozen input snapshot changed")
            if name.startswith(HERE):
                need(name in METADATA_ALLOWED and "gate7" not in name, "An unreviewed or unrun configuration was requested")
                need(name not in metadata or metadata[name][1] == expected, "A metadata path changed between runs")
                metadata[name] = (inside(run / "input_snapshot", name), expected)
    local_plan_name = HERE + "engineering_plan_002.json"
    if local_plan_name in metadata:
        local_plan = read(metadata[local_plan_name][0])
        name, expected = local_plan["previous_plan_file"], local_plan["previous_plan_raw_sha256"]
        need(name == HERE + "engineering_plan_001.json" and digest(inside(workspace, name).read_bytes()) == expected,
             "The closed original engineering phase plan changed")
        metadata[name] = (inside(workspace, name), expected)
    formal_plan_name = HERE + "experiment_plan_002.json"
    if formal_plan_name in metadata:
        formal_plan = read(metadata[formal_plan_name][0])
        name, expected = formal_plan["fresh_seed_scan_file"], formal_plan["fresh_seed_scan_raw_sha256"]
        need(name == HERE + "fresh_seed_scan_002.json" and digest(inside(workspace, name).read_bytes()) == expected,
             "The exact preregistered fresh-seed scan changed")
        metadata[name] = (inside(workspace, name), expected)
    old = old_bindings(protected, prior_prepared, project)
    manifests = []
    for name, raw in prior.items():
        if name.endswith("source_manifest.json"):
            data = json.loads(raw)
            manifests.extend((name, digest(raw), entry) for entry in data.get("files", []) + data.get("shared_source_bindings", []))
    shared = []
    files, mapping = [], []

    def add(original, path, role, expected, destination=None):
        raw = Path(path).read_bytes()
        need(digest(raw) == expected, "An explicitly whitelisted actual source or metadata changed")
        base.private_paths(raw)
        destination = destination or PUBLIC + original
        if destination.endswith(".py"):
            ast.parse(raw.decode("utf8"), filename=destination)
        need(not destination.endswith((".npz", ".jsonl", ".gz", ".mp4", ".log")), "Raw data/assets may not be published")
        files.append((destination, raw))
        mapping.append({"role": role, "original_file": original, "original_sha256": expected,
            "published_file": destination, "published_sha256": digest(raw), "transform": "unchanged_raw_bytes"})

    for name, expected in sorted(sources.items()):
        if name in NEW_RUNTIME_ALLOWED:
            add(name, locations[name], "actually_used_runtime", expected)
            continue
        matches = [(manifest, raw_sha, entry) for manifest, raw_sha, entry in manifests
            if entry.get("original_file") == name and entry.get("original_sha256") == expected
            and entry.get("published_file") in prior and digest(prior[entry["published_file"]]) == entry["published_sha256"]]
        need(matches, "Actual dependency has no unchanged reviewed public ancestor: " + name)
        manifest, raw_sha, entry = sorted(matches, key=lambda item: (item[0], item[2]["published_file"]))[0]
        shared.append({**{key: entry[key] for key in ("original_file", "original_sha256", "published_file", "published_sha256", "transform")},
            "source_manifest_file": manifest, "source_manifest_sha256": raw_sha})
    need(len(shared) in (26, 27), "Expected common25 plus existing balanced ancestry/engineering score")
    for name, expected in tools.items():
        add(name, inside(workspace, name), "actually_used_posthoc_or_cpu_test", expected)
    for name, (path, expected) in sorted(metadata.items()):
        add(name, path, "actual_frozen_configuration_or_plan", expected)
    # Only compact receipts/small freeze JSON explicitly named by the final audit.
    for key in ("phase1_finalization", "finalization", "engineering_selection", "fixed_strategy"):
        entry = audit.get(key)
        if entry is not None:
            need(set(entry) >= {"file", "sha256"}, "Final receipt/checkpoint needs an explicit raw binding")
            path = inside(workspace, entry["file"]) if entry["file"].startswith("droplet_out/") else inside(workspace / RUN, entry["file"])
            destination = PUBLIC + ("models/" if key in ("engineering_selection", "fixed_strategy") else "") + key + ".json"
            add(entry["file"], path, key, entry["sha256"], destination)
    image_path = workspace / PLOTS / "upstream40_results.png"
    plot_json = workspace / PLOTS / "upstream40_results.json"
    plot = read(plot_json)
    need(plot["kind"] == "upstream40_actual_plot_v1" and plot["no_synthetic_or_previous_result_substitution"] is True
         and plot["overall_audit_sha256"] == selected["overall_audit_sha256"]
         and plot["curator_source_sha256"] == tools[HERE + "curate_upstream_results.py"]
         and plot["plotter_source_sha256"] == tools[HERE + "plot_upstream_results.py"]
         and plot["actual_case_counts"] == selected["actual_case_counts"]
         and plot["selected_summary_sha256"] == digest((workspace / RUN / "upstream40_selected.json").read_bytes())
         and same_summary(read(workspace / RUN / "upstream40_selected.json"), selected), "Actual figure/report provenance changed")
    image = image_path.read_bytes()
    need(image.startswith(b"\x89PNG\r\n\x1a\n") and digest(image) == plot["image_sha256"], "Actual PNG changed")
    files.append((PLOT_PUBLIC, image))
    manifest = {"schema_version": 1, "kind": "upstream40_bounded_combined_publication_v1", "report_file": REPORT,
        "report_sha256": digest((project / REPORT).read_bytes()),
        "independent_audit_raw_sha256": selected.get("independent_audit_raw_sha256", selected.get("overall_audit_sha256")),
        "actual_formal_stages": list(stages), "previous_mapped_targets_preserved_during_preparation": len(prior),
        "actual_case_counts": selected["actual_case_counts"], "outcome": selected["outcome"],
        "reviewed_posthoc_source_sha256": tools, "model_sha256": audit["model_sha256"],
        "checkpoint_timelines": timelines, "plot_sidecar_sha256": digest(plot_json.read_bytes()),
        "source_sha256": sources, "source_count": len(sources), "shared_source_bindings": shared,
        "source_inventories_by_run": {r["label"]: r["protocol"]["source_sha256"] for r in records},
        "input_inventories_by_run": {r["label"]: r["protocol"]["input_sha256"] for r in records},
        "gui_default_sha256_unchanged": records[0]["protocol"]["gui_sha256"],
        "protected_file_sha256": protected, "protected_file_bindings": old, "files": mapping,
        "plots": [{"file": PLOT_PUBLIC, "sha256": digest(image)}], "original_strict_standard_unchanged": True,
        "default_gui_deployment": False, "all_continuous_goals_guaranteed": False, "raw_logs_or_assets_distributed": False}
    raw = json.dumps(manifest, indent=2, allow_nan=False).encode() + b"\n"
    base.private_paths(raw)
    files.extend(((PUBLIC + "source_manifest.json", raw), (PUBLIC + "README.md", README.encode()),
                  (PUBLIC + ".gitattributes", ATTRIBUTES.encode())))
    need(len(files) == len({name for name, raw in files}) and not set(prior) & {name for name, raw in files},
         "The new explicit archive would overwrite an older mapped target")
    independent_summary_check(selected)
    return files


def verify_public(project):
    project = Path(project).resolve()
    manifest_path = project / PUBLIC / "source_manifest.json"
    if not manifest_path.exists():
        need(not (project / REPORT).exists(), "A selected upstream report requires its reviewed completed archive")
        return
    manifest = read(manifest_path)
    expected_paths = {entry["published_file"] for entry in manifest["files"]} | {
        PUBLIC + "source_manifest.json", PUBLIC + "README.md", PUBLIC + ".gitattributes"}
    actual_paths = {path.relative_to(project).as_posix() for path in (project / PUBLIC).rglob("*")
        if path.is_file() and not ("__pycache__" in path.parts and path.suffix == ".pyc")}
    need(actual_paths == expected_paths, "An unlisted raw log, cache, third-party asset or other file entered the archive")
    need(manifest["kind"] == "upstream40_bounded_combined_publication_v1"
         and digest((project / REPORT).read_bytes()) == manifest["report_sha256"], "Selected upstream report changed")
    need(manifest["default_gui_deployment"] is False and manifest["all_continuous_goals_guaranteed"] is False
         and manifest["raw_logs_or_assets_distributed"] is False and manifest["original_strict_standard_unchanged"] is True,
         "An unsupported deployment/generalization or task relaxation claim appeared")
    source_entries = {}
    tools = ready_tools(tuple(manifest["actual_formal_stages"]))
    need(manifest["reviewed_posthoc_source_sha256"] == tools, "Final actually used posthoc pins changed")
    seen_tools, seen_models, seen_metadata = {}, {}, set()
    for entry in manifest["files"]:
        path = inside(project, entry["published_file"])
        raw = path.read_bytes()
        need(entry["published_file"].startswith(PUBLIC) and digest(raw) == entry["published_sha256"]
             and entry["original_sha256"] == entry["published_sha256"] and entry["transform"] == "unchanged_raw_bytes",
             "Original/new public bytes or provenance changed")
        need(not path.name.endswith((".npz", ".jsonl", ".gz", ".log", ".mp4")), "Raw data/assets entered the archive")
        if path.suffix == ".py":
            ast.parse(raw.decode("utf8"), filename=str(path))
        if entry["role"] == "actually_used_runtime":
            need(entry["original_file"] in NEW_RUNTIME_ALLOWED, "A runtime was added outside the explicit allowlist")
            source_entries[entry["original_file"]] = entry["original_sha256"]
        elif entry["role"] == "actually_used_posthoc_or_cpu_test":
            need(entry["original_file"] in tools and entry["original_sha256"] == tools[entry["original_file"]],
                 "A posthoc or CPU test was added outside the reviewed explicit source list")
            seen_tools[entry["original_file"]] = entry["original_sha256"]
        elif entry["role"] == "actual_frozen_configuration_or_plan":
            need(entry["original_file"] in METADATA_ALLOWED, "An unused configuration or plan entered publication")
            seen_metadata.add(entry["original_file"])
        elif entry["role"] in ("engineering_selection", "fixed_strategy"):
            name = entry["role"] + ".json"
            need(entry["published_file"] == PUBLIC + "models/" + name, "A frozen checkpoint moved or was relabelled")
            seen_models[name] = entry["original_sha256"]
        else:
            need(entry["role"] in ("phase1_finalization", "finalization")
                 and entry["published_file"] == PUBLIC + entry["role"] + ".json", "An unreviewed artifact entered the archive")
    need(seen_tools == tools and seen_models == manifest["model_sha256"], "An actual posthoc source or frozen checkpoint was omitted")
    for entry in manifest["shared_source_bindings"]:
        verify_binding(project, entry)
        source_entries[entry["original_file"]] = entry["original_sha256"]
    need(source_entries == manifest["source_sha256"], "Actual source union lost or invented an implementation")
    need(len(manifest["protected_file_bindings"]) == len(manifest["protected_file_sha256"]) == 66,
         "All66 older versions must remain bound")
    for entry in manifest["protected_file_bindings"]:
        need(entry["original_sha256"] == manifest["protected_file_sha256"][entry["original_file"]], "An old original hash was rebound")
        verify_binding(project, entry)
    selected = read(project / REPORT)
    need(selected["default_gui_deployment"] is False and selected["all_continuous_goals_guaranteed"] is False,
         "Selected record invented a deployment or arbitrary-target result")
    independent_summary_check(selected)
    need(manifest["actual_case_counts"] == selected["actual_case_counts"] and manifest["outcome"] == selected["outcome"]
         and manifest["actual_formal_stages"] == selected["actual_formal_stages"]
         and manifest["model_sha256"] == {name: value["sha256"] for name, value in selected["models"].items()},
         "Actual phase denominators, outcome or small frozen model bindings changed")
    need(len(manifest["files"]) == len({entry["published_file"] for entry in manifest["files"]}), "An archive destination was duplicated")
    need(manifest["source_inventories_by_run"] == {entry["run_label"]: entry["source_sha256"] for entry in selected["run_provenance"]}
         and manifest["input_inventories_by_run"] == {entry["run_label"]: entry["input_sha256"] for entry in selected["run_provenance"]},
         "Authentic engineering/formal inventories were conflated")
    frozen_union = {}
    for values in manifest["source_inventories_by_run"].values():
        for name, expected in values.items():
            need(name not in frozen_union or frozen_union[name] == expected, "An original frozen source path changed between phases")
            frozen_union[name] = expected
    need(frozen_union == manifest["source_sha256"], "The source union differs from actual per-run inventories")
    for entry in selected["run_provenance"]:
        need(entry["protected_file_sha256"] == manifest["protected_file_sha256"]
             and entry["gui_sha256"] == manifest["gui_default_sha256_unchanged"], "Old66 or GUI bytes changed between actual runs")
    need(len(manifest["checkpoint_timelines"]) == len(selected["actual_formal_stages"]), "A formal freeze proof was omitted")
    for timeline in manifest["checkpoint_timelines"]:
        stage = timeline["stage"]
        name = "engineering_selection.json" if stage == "validation" else "fixed_strategy.json"
        value = read(project / PUBLIC / "models" / name)
        need(stage in selected["actual_formal_stages"] and timeline["checkpoint_file"] == name
             and timeline["checkpoint_sha256"] == selected["models"][name]["sha256"]
             and timeline["created_at_utc"] == value["created_at_utc"] == selected["models"][name]["created_at_utc"]
             and timeline["actual_reset_count"] == (4 if stage == "validation" else 20)
             and timeline["freeze_precedes_every_actual_reset"] is True
             and utc(value["created_at_utc"]) < utc(timeline["earliest_actual_reset_utc"]) <= utc(timeline["latest_actual_reset_utc"]),
             "The public checkpoint/pre-reset timeline proof changed")
        need(value["test_used_for_selection"] is False and all(row["declared_policy"] == value["profiles"][row["role"]]
             for row in selected["cases"] if row["phase"] == stage), "Actual fresh profiles were changed after selection")
    for image in manifest["plots"]:
        raw = inside(project, image["file"]).read_bytes()
        need(image["file"] == PLOT_PUBLIC and raw.startswith(b"\x89PNG\r\n\x1a\n") and digest(raw) == image["sha256"],
             "An actual selected figure changed")
    base = load(project, "tools/adaptive_response_bundle.py", "upstream40_verify_public_base")
    base.private_paths((project / REPORT).read_bytes())
    base.private_paths(manifest_path.read_bytes())
