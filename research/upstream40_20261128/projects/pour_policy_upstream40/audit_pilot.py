"""Independent engineering evidence audit; a valid record is not task success."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
HERE = "projects/pour_policy_upstream40/"
KIND = "upstream40_engineering_pilot_v1"
PARENT = "projects/pour_policy_balanced40/audit_balanced_run.py"
PARENT_SHA = "d25ada622aefab3e39afd7ba6c6f986edcd7a0e53c1b6015307b57f988dd883e"
COLLECTOR = HERE + "run_pilot.py"
COLLECTOR_SHA = "ae66beba3dd271edc53018effce3ddc8546bec6721ed45808365ed9811b254d8"
DIAGNOSTIC = HERE + "diagnostic_env.py"
DIAGNOSTIC_SHA = "509fea480944354c2bd43d8e3e32cbc47cb4a84ede1d4593f2e0025bd5daf790"
CONTROLLERS = {"projects/pour_policy_balanced40/balanced_control.py":
    "55ded06cdacd0b196c9629816334ecfe92da99eca26fff1510366b6acffaccc1",
    HERE + "upstream_control.py": "aee219ffef12b467a36483e87bca12a4d9c44f8528249833fea0ba1871586d84"}


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON: " + value)
    return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=reject)


def physical_tools(root, controller):
    path = root / PARENT
    need(sha(path) == PARENT_SHA, "Frozen numerical audit changed")
    spec = importlib.util.spec_from_file_location("upstream_pinned_balanced_audit", path)
    stage = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stage
    spec.loader.exec_module(stage)
    physical, original = stage.load_physical_audit(root)
    namespace = dict(original.__globals__)
    namespace.update(COLLECTOR_SOURCE=COLLECTOR, CONTROLLER_SOURCE=controller, CYCLE_KINDS=(KIND,))
    # The pilot has a config schedule instead of a matrix and three additional
    # separately hash-bound diagnostic artifacts. Adapt ONLY that inventory
    # predicate; the complete original numerical body remains unchanged.
    tree = ast.parse(inspect.getsource(original))
    expected = ast.parse('set(row["artifacts"]) <= {action_name, post_name}', mode="eval").body
    replacement = ast.parse('set(row["artifacts"]) <= ({action_name, post_name} | diagnostic_artifact_paths(row))', mode="eval").body
    class InventoryAdapter(ast.NodeTransformer):
        count = 0
        def visit_Compare(self, node):
            if ast.dump(node, include_attributes=False) == ast.dump(expected, include_attributes=False):
                self.count += 1
                return replacement
            return self.generic_visit(node)
    adapter = InventoryAdapter()
    tree = ast.fix_missing_locations(adapter.visit(tree))
    need(adapter.count == 1, "Only the known artifact-inventory predicate may be adapted")
    namespace["diagnostic_artifact_paths"] = diagnostic_artifact_paths
    exec(compile(tree, str(root / HERE / "audit_pilot.py") + "::inventory_adapter", "exec"), namespace)
    episode = namespace["audit_episode"]
    return stage, physical, episode


def diagnostic_artifact_paths(row):
    receipt = row.get("diagnostics")
    if receipt is None:
        return set()
    names = receipt["artifacts"]
    need(len(names) == 3 and all(Path(name).name == name for name in names)
         and {name.rsplit(".", 1)[-1] for name in names} == {"gz", "npz", "json"},
         "Only three explicit local diagnostic artifacts may extend the raw inventory")
    return {"diagnostics/" + name for name in names}


def compare_reference(run, row, report, plan, root, ref):
    bindings = plan["config"]["known_reference_sha256"]
    need(len(bindings) == 4, "One complete original baseline reference required")
    for name, expected in bindings.items():
        need(sha(ref.inside(root, name)) == expected, "Original baseline artifact changed")
    old = read(ref.inside(root, next(name for name in bindings if "/completed/" in name)))
    action, _ = ref.gz(ref.inside(root, next(name for name in bindings if name.endswith(".steps.jsonl.gz"))))
    old_steps = [item for item in action if item["type"] == "step"]
    old_direct = [item for item in action if item["type"] == "direct_step_evidence"]
    need(old["seed"] == row["seed"] == 199308 and old["target_ml"] == row["target_ml"] == 40.
         and all(row["declared_policy"][key] == value for key,value in old["declared_policy"].items()),
         "Seen baseline target/initial state or unchanged fine profile was changed")
    equal = len(old_steps) == len(report["raw_steps"]) == len(old_direct) == len(report["raw_direct"])
    for a, b in zip(old_steps, report["raw_steps"]):
        equal = equal and all(a[key] == b[key] for key in ("step", "physical_time_s", "physics_dt_s", "source_time", "truth"))
        if a["step"]:
            equal = equal and a["solver_substeps"] == b["solver_substeps"]
        else:
            need(a["physical_time_s"] == b["physical_time_s"] == 0.
                 and min(a["solver_substeps"], b["solver_substeps"]) >= 4,
                 "The inherited-counter exception is limited to t0 before any actual frame")
    for a, b in zip(old_direct, report["raw_direct"]):
        equal = equal and all(a[key] == b[key] for key in ("step", "physical_time_s", "kinematics", "partitions", "maximum_all_label_spilled_particles"))
    old_post, _ = ref.gz(ref.inside(root, next(name for name in bindings if name.endswith(".post.jsonl.gz"))))
    new_post, _ = ref.gz(ref.inside(run, report["post_name"]))
    post_equal = len(old_post) == len(new_post) == 120 and all(
        all(a[key] == b[key] for key in ("step", "physical_time_s", "measurement", "kinematics"))
        for a, b in zip(old_post, new_post))
    events_equal = old["response_events"] == row["response_events"]
    return {"verified": bool(equal and post_equal and events_equal),
        "source_reference_sha256": bindings, "full_action_logged_frames": len(old_steps),
        "all_available_logged_water_motion_partitions_equal": equal,
        "post120_measurements_and_kinematics_equal": post_equal,
        "original_response_events_equal": events_equal,
        "zero_time_inherited_last_substeps": {"reference": old_steps[0]["solver_substeps"],
            "diagnostic": report["raw_steps"][0]["solver_substeps"],
            "is_actual_completed_frame": False, "excluded_from_equivalence_only": True,
            "source_file": "assets/robot_testtube_pour/scripts/liquid.py",
            "source_sha256": plan["source_sha256"]["assets/robot_testtube_pour/scripts/liquid.py"]},
        "does_not_claim_old_unlogged_individual_particle_trajectories_equal": True}


def diagnostic_evidence(run, row, report, plan, ref):
    import numpy as np
    receipt = row["diagnostics"]
    for name, expected in receipt["artifacts"].items():
        need(sha(ref.inside(run / "diagnostics", name)) == expected
             and row["artifacts"]["diagnostics/" + name] == expected, "Diagnostic artifact binding differs")
    event_path = next(name for name in receipt["artifacts"] if name.endswith(".events.jsonl.gz"))
    records, error = ref.gz(run / "diagnostics" / event_path)
    need(error is None and records[0]["source_sha256"] == DIAGNOSTIC_SHA, "Diagnostic source/header differs")
    observations = records[1:]
    need(all(item["type"] == "upstream_read_only_particle_observation" for item in observations), "Unknown diagnostic sample")
    need(len(observations) == row["result"]["physical_steps"] + 1 + 120
         and receipt["summary"]["observed_frames"] == len(observations), "One diagnostic sample per actual frame required")
    for index, item in enumerate(observations):
        need(abs(item["physical_time_s"] - index / 60.) <= 1e-8
             and item["physics_or_particle_arrays_modified"] is False, "Diagnostic clock or observer scope differs")
    summary_path = next(name for name in receipt["artifacts"] if name.endswith(".summary.json"))
    need(read(run / "diagnostics" / summary_path) == receipt["summary"], "Diagnostic summary differs")
    snapshot_path = next(name for name in receipt["artifacts"] if name.endswith(".source_prefix.npz"))
    with np.load(run / "diagnostics" / snapshot_path, allow_pickle=False) as z:
        times, ids = z["physical_time_s"], z["source_particle_ids"]
        points, velocities = z["world_position_m"], z["world_velocity_m_s"]
        poses, rotations = z["actual_tube_pose_xyzw"], z["actual_tube_rotation"]
        need(points.dtype == velocities.dtype == np.float32 and points.shape == velocities.shape == (len(times), 2880, 3)
             and len(set(ids.tolist())) == 2880 and np.all(z["initial_source_labels"] == 1)
             and np.isfinite(points).all() and np.isfinite(velocities).all(), "Actual copied source identities/states differ")
        first = next((event["physical_time_s"] for event in row["response_events"] if event["type"] == "response_cycle_start"), None)
        boundary = min(4., first) if first is not None else min(4.,row["result"]["physical_time_s"]+2.)
        need(times[0] == 0. and times[-1] == boundary == receipt["summary"]["snapshot_end_s"]
             and np.all(times <= boundary) and len(times) == int(round(boundary * 60.)) + 1,
             "Source snapshots must end at the real first-cycle boundary without future frames")
        for index, t in enumerate(times):
            detail = report["raw_direct"][index]
            need(abs(t - detail["physical_time_s"]) <= 1e-8
                 and np.array_equal(poses[index], np.asarray(detail["kinematics"]["actual_tube_pose_xyzw"], dtype=np.float32)),
                 "Source snapshot and raw actual collider differ")
            local = (points[index].astype(float) - poses[index, :3]) @ rotations[index]
            zz, rr = local[:, 2], np.sum(local[:, :2]**2, axis=1)
            cavity = (zz >= 0.) & (zz <= .18) & np.where(zz < .0135, rr + (zz-.0135)**2 <= .0135**2, rr <= .0135**2)
            delta = points[index].astype(float) - [.48, .1, .004]
            beaker = (np.sum(delta[:, :2]**2, axis=1) <= .065**2) & (delta[:, 2] >= 0.) & (delta[:, 2] <= .14)
            free = ~(cavity | beaker)
            spill = free & (points[index, :, 2] <= .0027)
            counts = {"tube_remaining": int(cavity.sum()), "tube_to_beaker": int(beaker.sum()),
                "tube_spilled": int(spill.sum()), "tube_airborne": int((free & ~spill).sum())}
            need(all(detail["partitions"][key] == value for key, value in counts.items()),
                 "Independent full-R source history counts differ from actual raw physics")
    return {"artifact_sha256": receipt["artifacts"], "source_snapshot_frames": len(times),
        "source_ids": len(ids), "events": receipt["summary"]["events"],
        "source_history_counts_cross_bound_to_raw_physics": True,
        "first_spilled_identities": receipt["summary"]["first_spilled_identities"]}


def audit(run, root=ROOT):
    run, root = Path(run).resolve(), Path(root).resolve()
    summary, job, plan = (read(run / name) for name in ("summary.json", "job_state.json", "protocol.json"))
    need(summary["complete"] is True and job["state"] == "complete" and job["pid"] is None
         and not (run / "worker.lock").exists(), "Require completed exited engineering worker")
    config = plan["config"]
    need(plan["kind"] == KIND and plan["development_only"] is True and config["development_only"] is True
         and summary["development_only"] is True and summary["gui_deployment"] is False,
         "This is a bounded engineering diagnostic, never a holdout or deployment")
    identity = hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k != "protocol_id"},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    need(identity == plan["protocol_id"] == summary["protocol_id"], "Canonical protocol identity differs")
    controller = plan["controller_source"]
    need(controller in CONTROLLERS and plan["source_sha256"][controller] == CONTROLLERS[controller]
         and plan["collector_source"] == COLLECTOR and plan["source_sha256"][COLLECTOR] == COLLECTOR_SHA
         and plan["source_sha256"][DIAGNOSTIC] == DIAGNOSTIC_SHA,
         "Pinned actual experiment/controller/diagnostic ownership differs")
    need(len(plan["source_sha256"]) == (29 if controller.startswith("projects/pour_policy_balanced40/") else 30)
         and len(plan["input_sha256"]) == 8 and len(plan["gui_sha256"]) == 3
         and len(plan["protected_file_sha256"]) == 66, "Frozen evidence inventories differ")
    stage, physical, episode = physical_tools(root, controller)
    ref = physical.load_cpu_reference(root)
    for category in ("source_sha256", "input_sha256", "gui_sha256", "protected_file_sha256"):
        for name, expected in plan[category].items():
            need(sha(ref.inside(root, name)) == expected, "Current frozen file changed: " + name)
            folder = ("source_snapshot" if category == "source_sha256" else "input_snapshot" if category == "input_sha256"
                else None if category == "gui_sha256" or any(name in plan[c] for c in ("source_sha256", "input_sha256", "gui_sha256")) else "protected_snapshot")
            if folder:
                need(sha(ref.inside(run / folder, name)) == expected, "Frozen snapshot changed: " + name)
    for key,value in {"spacing_m": .0027,"particle_ml": .019683,"total_particles":11625,"source_particles":2880,
        "deadline_s":24.,"post_seconds":2.,"absolute_tolerance_ml":.5,"relative_tolerance":.001,"peak_all_label_spill_limit":1}.items():
        physical.close(plan[key], value, "Unchanged physical/task contract: " + key)
    rows = [json.loads(line, parse_constant=ref.reject_constant) for line in (run / "episodes.jsonl").read_text().splitlines()]
    need(len(rows) == summary["episodes"] == config["maximum_actual_cases"] == len(config["cases"])
         and [r["episode_id"] for r in rows] == [c["case_id"] for c in config["cases"]], "Every configured attempt must remain")
    fingerprint = hashlib.sha256(json.dumps({"sources":plan["source_sha256"],"inputs":plan["input_sha256"],"spacing":.0027},sort_keys=True).encode()).hexdigest()
    geometry = ref.Geometry(run,root,plan)
    reports = []
    for row,case in zip(rows,config["cases"]):
        need(row["stage"] == "engineering" and row["split"] == "development" and row["role"] == case["role"]
             and row["seed"] == case["seed"] and row["target_ml"] == case["target_ml"] == 40.
             and row["declared_policy"] == case["policy"] and row["physics_fingerprint"] == fingerprint
             and read(run / "completed" / (row["episode_id"] + ".json")) == row, "Configured actual condition/sidecar changed")
        schedule_view = {**plan, "matrix": {"cases": [{**c,"split":"development"} for c in config["cases"]]}}
        report = episode(run,row,schedule_view,geometry,ref)
        audited = physical.audit_post(run,row,report,ref)
        for key,tol in (("refine_assessment",.5),("easy_assessment",1.)):
            need(row[key] == stage.tolerance_assessment(row["result"],audited["strict_assessment"],tol), "Independent closed task gate differs")
        audited.update(refine_assessment=row["refine_assessment"],easy_assessment=row["easy_assessment"],role=row["role"],stage=row["stage"])
        if config["diagnostics"]:
            audited["diagnostics"] = diagnostic_evidence(run,row,report,plan,ref)
            audited["known_baseline_equivalence"] = compare_reference(run,row,report,plan,root,ref)
            if controller.startswith("projects/pour_policy_balanced40/"):
                need(audited["known_baseline_equivalence"]["verified"], "Read-only diagnostic changed available baseline physics")
        reports.append(audited)
    need(summary["primary_passes"] == sum(r["refine_assessment"]["feasible"] for r in reports), "Primary task counts differ")
    return {"complete":True,"pass":True,"kind":KIND,"scope":"independent_engineering_physical_and_identity_audit_not_task_success",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"protocol_id":plan["protocol_id"],"episodes_audited":len(rows),
        "primary_passes":summary["primary_passes"],"source_sha256":plan["source_sha256"],"input_sha256":plan["input_sha256"],
        "gui_sha256":plan["gui_sha256"],"protected_file_sha256":plan["protected_file_sha256"],
        "all_current_and_snapshot_sha_unchanged":True,"episode_reports":reports,
        "input_artifact_sha256":{name:sha(run/name) for name in ("protocol.json","summary.json","job_state.json","versions.json","episodes.jsonl")},
        "auditor_source_sha256":sha(__file__),"pinned_parent_sha256":PARENT_SHA,"default_gui_deployment":False}


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();result=audit(args.run)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("episode_reports","source_sha256","input_sha256","gui_sha256","protected_file_sha256")},indent=2))
