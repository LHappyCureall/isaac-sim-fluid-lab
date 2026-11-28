"""Compact only a completed independently audited upstream40 experiment; no fitting."""
import argparse
from datetime import datetime,timezone
import hashlib,json,math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent

def need(ok,message):
    if not ok:raise ValueError(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    def reject(value):raise ValueError("Nonfinite JSON:"+value)
    return json.loads(Path(path).read_text(encoding="utf8"),parse_constant=reject)

def compact(row,stage,run):
    r,a=row["result"],row["refine_assessment"]
    post=row.get("post_observation") or {}
    post_error=post.get("error")
    actual_cycles=sum(e["type"]=="response_cycle_start" for e in row["response_events"])
    return {"phase":stage,"run_label":run.name,"stage":row["stage"],"episode_id":row["episode_id"],
        "role":row["role"],"seed":row["seed"],"target_ml":row["target_ml"],"declared_policy":row["declared_policy"],
        "started_at_utc":row.get("started_at_utc"),"completed_at_utc":row.get("completed_at_utc"),
        "received_ml":r["received_ml"],"error_ml":r["error_ml"],"absolute_error_ml":abs(r["error_ml"]),
        "physical_action_seconds":r["physical_time_s"],"action_compute_wall_seconds":r["wall_seconds"],
        "compute_wall_seconds_including_post":row["wall_seconds"],"post_physical_seconds":post.get("duration_s"),
        "post_observation_error_sha256":None if post_error is None else hashlib.sha256(str(post_error).encode()).hexdigest(),
        "peak_all_label_spill_particles":a["maximum_all_label_spilled_particles"],"valid_evidence":a["valid_evidence"],
        "mass_conserved":r["mass_conserved"],"all_states_finite":r["all_states_finite"],
        "full_home_within_deadline":a["full_home_within_deadline"],"no_late_dose_change":a["no_late_dose_change"],
        "refine_feasible":a["feasible"],"easy_feasible":row["easy_assessment"]["feasible"],
        "original_strict_feasible":row["strict_assessment"].get("feasible",row["strict_assessment"].get("success",False)),
        "actual_cycles_started":actual_cycles,"measurement_basis":r["measurement_basis"],
        "measurement_physical_time_s":r["measurement_physical_time_s"],"termination_reason":r["termination_reason"],
        "protocol_id":row["protocol_id"],"physics_fingerprint":row["physics_fingerprint"],
        "original_action_sha256":row["artifacts"]["traces/"+row["episode_id"]+".steps.jsonl.gz"],
        "original_post_sha256":row["artifacts"].get("traces/"+row["episode_id"]+".post.jsonl.gz"),
        "completed_sidecar_sha256":sha(run/"completed"/(row["episode_id"]+".json"))}

def metrics(rows):
    if not rows:return None
    n=len(rows)
    return {"cases":n,"joint_passes":sum(r["refine_feasible"] for r in rows),
        "dose_passes":sum(r["target_ml"]-.5<=r["received_ml"]<=r["target_ml"]+.5 for r in rows),
        "original_strict_joint_passes":sum(r["original_strict_feasible"] for r in rows),
        "mae_ml":sum(abs(r["error_ml"]) for r in rows)/n,"worst_absolute_error_ml":max(abs(r["error_ml"]) for r in rows),
        "mean_signed_error_ml":sum(r["error_ml"] for r in rows)/n,
        "minimum_received_ml":min(r["received_ml"] for r in rows),"maximum_received_ml":max(r["received_ml"] for r in rows),
        "mean_physical_action_seconds":sum(r["physical_action_seconds"] for r in rows)/n,
        "maximum_physical_action_seconds":max(r["physical_action_seconds"] for r in rows),
        "mean_action_compute_wall_seconds":sum(r["action_compute_wall_seconds"] for r in rows)/n,
        "mean_compute_wall_seconds_including_post":sum(r["compute_wall_seconds_including_post"] for r in rows)/n,
        "maximum_peak_all_label_spill_particles":max(r["peak_all_label_spill_particles"] for r in rows)}

def build_summary(run,audit_path=None,audit_raw_sha256=None):
    run=Path(run).resolve();audit_path=Path(audit_path or run/"overall_audit.json")
    if audit_raw_sha256 is not None:need(sha(audit_path)==audit_raw_sha256,"Independent overall audit changed")
    audit=read(audit_path);need(audit.get("complete") is True and audit.get("pass") is True,"A completed physical-integrity audit is required before curation")
    rows=[];proof=[]
    for record in audit["runs"]:
        actual=(ROOT/record["run"]).resolve();need(actual.is_relative_to(ROOT/"droplet_out/pour_policy_upstream40"),"Run escapes experiment output")
        audit_name=record.get("audit_file","audit.json" if record["stage"] in ("validation","test") else "independent_audit.json")
        path=(actual/audit_name).resolve();need(path.is_relative_to(actual) and sha(path)==record["audit_sha256"],"Original stage audit changed")
        a=read(path);need(a["complete"] is True and a["pass"] is True,"Original physical audit incomplete")
        for name,digest in record["input_artifact_sha256"].items():need(sha(actual/name)==digest,"Audited stage completion artifact changed")
        original=[json.loads(line) for line in (actual/"episodes.jsonl").read_text().splitlines() if line.strip()]
        for row in original:
            need(read(actual/"completed"/(row["episode_id"]+".json"))==row,"Original completed sidecar changed")
            for name,digest in row["artifacts"].items():need(sha(actual/name)==digest,"Original action/post/diagnostic artifact changed")
            item=compact(row,record["stage"],actual)
            matching=[report for report in a["episode_reports"] if report["episode_id"]==row["episode_id"]]
            need(len(matching)==1,"An actual case lacks its independent physical audit")
            item["actual_reset_started_utc"]=matching[0].get("actual_reset_started_utc")
            rows.append(item)
        protocol=read(actual/"protocol.json")
        proof.append({"run_label":actual.name,"phase":record["stage"],"audit_sha256":sha(path),
            "protocol_id":protocol["protocol_id"],"source_sha256":protocol["source_sha256"],
            "input_sha256":protocol["input_sha256"],"gui_sha256":protocol["gui_sha256"],
            "protected_file_sha256":protocol["protected_file_sha256"],"input_artifact_sha256":record["input_artifact_sha256"]})
    need(len({(r["run_label"],r["episode_id"]) for r in rows})==len(rows),"Duplicate actual case")
    counts={stage:sum(r["phase"]==stage for r in rows) for stage in ["engineering_phase1","engineering_local","validation","test"]}
    need(counts==audit["actual_case_counts"],"Actual cases differ from independent ledger")
    group={phase:{role:metrics([r for r in rows if r["phase"]==phase and r["role"]==role]) for role in ["baseline","candidate"]} for phase in counts}
    pairs=[]
    for seed in sorted({r["seed"] for r in rows if r["phase"]=="test"}):
        matched={r["role"]:r for r in rows if r["phase"]=="test" and r["seed"]==seed}
        need(set(matched)=={"baseline","candidate"},"A held-out paired condition is missing")
        b,c=matched["baseline"],matched["candidate"]
        pairs.append({"seed":seed,"baseline":b,"candidate":c,
            "candidate_minus_baseline_absolute_error_ml":c["absolute_error_ml"]-b["absolute_error_ml"],
            "candidate_minus_baseline_physical_seconds":c["physical_action_seconds"]-b["physical_action_seconds"],
            "candidate_minus_baseline_peak_spill_particles":c["peak_all_label_spill_particles"]-b["peak_all_label_spill_particles"]})
    models={};selected_policy=None
    frozen_models=audit.get("model_sha256",{})
    for name in ["engineering_selection.json","fixed_strategy.json"]:
        path=run/name
        if path.exists():
            need(name in frozen_models and sha(path)==frozen_models[name],"Frozen model changed after the completed independent experiment audit")
            value=read(path);models[name]={"sha256":sha(path),"kind":value["kind"],"created_at_utc":value["created_at_utc"]}
            selected_policy=value["profiles"]["candidate"]
        else:need(name not in frozen_models,"An audited frozen model is missing")
    return {"schema_version":1,"kind":"upstream40_selected_results_v1","record_created_at_utc":datetime.now(timezone.utc).isoformat(),
        "actual_validation_date":"2026-11-28","outcome":audit["outcome"],"physical_integrity_passed":True,
        "overall_audit_sha256":sha(audit_path),"overall_auditor_source_sha256":audit["auditor_source_sha256"],
        "actual_case_counts":counts,"actual_engineering_cases":counts["engineering_phase1"]+counts["engineering_local"],
        "actual_formal_cases":counts["validation"]+counts["test"],"actual_formal_stages":[s for s in ["validation","test"] if counts[s]],
        "cases":rows,"groups":group,"test_pairs":pairs,"run_provenance":proof,
        "engineering_runs":[p for p in proof if p["phase"].startswith("engineering")],
        "stage_artifact_sha256":{p["phase"]:p["input_artifact_sha256"] for p in proof if p["phase"] in ("validation","test")},"models":models,
        "task":{"target_ml":40.,"absolute_tolerance_ml":.5,"deadline_physical_seconds":24.,"home_quiet_frames":12,"maximum_peak_all_label_spill_particles":1,"post_physical_seconds":2.},
        "particle_volume_ml":.019683,"particle_count":11625,"source_particle_count":2880,
        "method":"Finite real-liquid coarse-stop and return calibration; no CEM/PPO/neural policy fitting.",
        "first_correction_angle_deg":87.1,"retry_angle_deg":87.2,"coarse_requested_tilt_deg_s":24.8,
        "selected_retract_cap_deg_s":None if selected_policy is None else selected_policy["coarse_retract_tilt_deg_s"],
        "selected_stop_reserve_ml":None if selected_policy is None else selected_policy["coarse_stop_reserve_ml"],
        "all_failures_retained":True,"test_used_for_selection":False,"old20_and30_versions_unchanged":True,
        "default_gui_deployment":False,"all_continuous_goals_guaranteed":False,
        "measurement":"Privileged quantized particle-mass truth with actual full collider rotation; not wrist force, a real scale or hardware evidence.",
        "wall_clock_scope":"Per-episode action_compute includes real liquid computation; compute_including_post includes reset/action/post, excludes process startup and final diagnostic serialization. Post is separate from action deadline.",
        "limitations":["Engineering conditions were already observed; they are not independent tests.","A narrow set of randomized initial particles/viscosity does not prove all initial conditions or continuous20-40mL goals.","Kinematic pregrasp and declared simulation acceleration envelope do not verify actuator torque or grasp friction.","The primary0.5mL criterion is separate from original0.04mL strict precision; no rounding or threshold relaxation."]}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();result=build_summary(args.run)
    with args.output.open("x",encoding="utf8") as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({"actual_case_counts":result["actual_case_counts"],"sha256":sha(args.output)}))
