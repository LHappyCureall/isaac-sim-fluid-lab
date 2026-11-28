"""Finalize the five preserved failed reserve-only engineering attempts.

This is a ledger audit of already independently audited physical records. It
does not rerun fluid, reselect tests, widen the dose band or invent formal runs.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
HERE="projects/pour_policy_upstream40/"
PLAN_FILE=HERE+"engineering_plan_001.json"
PLAN_SHA="1ee7bee20245dbec6452de3369f1a1cb1fed2cab970b280adb877e024f4dc564"
RUN_ROOT="droplet_out/pour_policy_upstream40/"
RUNS=tuple(RUN_ROOT+name for name in ("diagnostic_001","gentle30_001","gate6_001","gate8_001","gate10_001"))
AUDITORS={HERE+"audit_pilot.py":"8628f3ae97a3ad29a5da4d90c4a6ba7623c4ad1499f1fb9f2986174862e0a85f",
    HERE+"audit_gate_pilot.py":"e798f3bacca88c34d14597846a03ee5b65e1124c50c6a01ca1c3a921fc77b483"}
ARTIFACTS=("protocol.json","summary.json","job_state.json","versions.json","episodes.jsonl")
CRITERIA={"actual_target_ml":40.,"absolute_tolerance_ml":.5,"maximum_physical_action_s":24.,
    "original_home_quiet_frames":12,"peak_all_label_spill_limit":1,"post_s":2.}


def need(value,message):
    if not value:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):raise ValueError("Nonfinite JSON:"+value)
    return json.loads(Path(path).read_text(encoding="utf8"),parse_constant=reject)


def inside(root,name):
    path=(Path(root)/name).resolve()
    need(path.is_relative_to(Path(root).resolve()),"Evidence escapes its workspace")
    return path


def utc(value):
    result=datetime.fromisoformat(value.replace("Z","+00:00"))
    need(result.tzinfo is not None,"UTC timestamps must be explicit")
    return result.astimezone(timezone.utc)


def closed_assessment(row,strict,tolerance):
    dose=row["result"]["received_ml"]
    need(type(dose) in (int,float) and math.isfinite(dose),"Actual finite dose is required")
    passed=40.-tolerance<=dose<=40.+tolerance
    return {**strict,"dose_passed":passed,"tolerance_ml":tolerance,
        "feasible":bool(strict["valid_evidence"] and passed and strict["full_home_within_deadline"]
            and strict["spill_passed"] and strict["no_late_dose_change"])}


def inspect_run(relative,index,root=ROOT):
    run=inside(root,relative)
    protocol,summary,job,audit=(read(run/name) for name in ("protocol.json","summary.json","job_state.json","independent_audit.json"))
    need(summary["complete"] is True and job["state"]=="complete" and job["pid"] is None
        and not (run/"worker.lock").exists(),"Every original engineering worker must have completed and exited")
    auditor=HERE+("audit_pilot.py" if index<2 else "audit_gate_pilot.py")
    need(audit["complete"] is True and audit["pass"] is True and audit["auditor_source_sha256"]==AUDITORS[auditor]
        and sha(inside(root,auditor))==AUDITORS[auditor]
        and audit["protocol_id"]==protocol["protocol_id"]==summary["protocol_id"],"Original independent physical audit differs")
    need(set(audit["input_artifact_sha256"])==set(ARTIFACTS),"All original top artifacts must remain bound")
    for name,digest in audit["input_artifact_sha256"].items():need(sha(run/name)==digest,"An audited original artifact changed")
    rows=[json.loads(line) for line in (run/"episodes.jsonl").read_text(encoding="utf8").splitlines()]
    need(len(rows)==summary["episodes"]==len(protocol["config"]["cases"])==1,"Each original attempt must remain, without repetitions or omissions")
    row=rows[0];case=protocol["config"]["cases"][0];report=audit["episode_reports"][0]
    need(row["episode_id"]==case["case_id"]==report["episode_id"] and row["stage"]=="engineering"
        and row["split"]=="development" and row["seed"]==case["seed"]==199308
        and row["target_ml"]==case["target_ml"]==40. and row["declared_policy"]==case["policy"],"A seen engineering case was relabelled")
    need(read(run/"completed"/(row["episode_id"]+".json"))==row,"Completed sidecar differs from original journal")
    need({path.stem for path in (run/"completed").glob("*.json")}=={row["episode_id"]},"An engineering attempt was hidden from its ledger")
    need({path.relative_to(run).as_posix() for path in (run/"traces").glob("*.jsonl.gz")}
        =={name for name in row["artifacts"] if name.startswith("traces/")},"Extra or incomplete raw attempts must not disappear")
    for name,digest in row["artifacts"].items():need(sha(inside(run,name))==digest,"An original raw/diagnostic artifact changed")
    counts=(29 if index==0 else 30 if index==1 else 31,8,3,66)
    maps=("source_sha256","input_sha256","gui_sha256","protected_file_sha256")
    for category,count in zip(maps,counts):
        inventory=protocol[category]
        need(len(inventory)==count and audit[category]==inventory,"A source/input/GUI/protection inventory changed")
        for name,digest in inventory.items():
            need(sha(inside(root,name))==digest,"An earlier source/input/model changed")
            folder="source_snapshot" if category=="source_sha256" else "input_snapshot" if category=="input_sha256" else None
            if category=="protected_file_sha256" and not any(name in protocol[c] for c in maps[:3]):folder="protected_snapshot"
            if folder:need(sha(inside(run/folder,name))==digest,"An original snapshot changed")
    strict=row["strict_assessment"]
    need(strict==report["strict_assessment"] and strict==closed_assessment(row,strict,.04),"Original strict relative dose gate changed")
    for field,tol in (("refine_assessment",.5),("easy_assessment",1.)):
        expected=closed_assessment(row,strict,tol)
        need({k:v for k,v in row[field].items() if k!="task_kind"}==expected and row[field]==report[field],"Closed actual-dose gates differ")
    need(row["refine_assessment"]["feasible"] is False,"Phase1 finalization must reflect the five actual primary failures")
    need(utc(row["started_at_utc"])<utc(row["completed_at_utc"])<utc(audit["created_at_utc"]),"Audit chronology differs")
    if index==0:need(report["known_baseline_equivalence"]["verified"] is True,"Read-only diagnostic did not reproduce old available physics")
    if index>=2:
        need(row["declared_policy"]["coarse_stop_reserve_ml"]==(6.,8.,10.)[index-2]
            and report["pre_stop_reference_equivalence"]["verified"] is True,"Reserve attempts or intervention-boundary evidence changed")
    coarse=row["status"]["prefix_anchor_observation"]
    whole=[event for event in row["response_events"] if event["type"] in ("response_cycle_complete","response_cycle_unsettled")]
    return {"run":relative,"episode_id":row["episode_id"],"seed":199308,"seen_development_not_independent_holdout":True,
        "protocol_id":protocol["protocol_id"],"audit_raw_sha256":sha(run/"independent_audit.json"),
        "auditor_source_file":auditor,"auditor_source_sha256":AUDITORS[auditor],
        "input_artifact_sha256":audit["input_artifact_sha256"],"completed_sidecar_sha256":sha(run/"completed"/(row["episode_id"]+".json")),
        "raw_artifact_sha256":row["artifacts"],"source_sha256":protocol["source_sha256"],"input_sha256":protocol["input_sha256"],
        "gui_sha256":protocol["gui_sha256"],"protected_file_sha256":protocol["protected_file_sha256"],
        "declared_policy":row["declared_policy"],"started_at_utc":row["started_at_utc"],"completed_at_utc":row["completed_at_utc"],
        "received_ml":row["result"]["received_ml"],"error_ml":row["result"]["error_ml"],
        "action_physical_seconds":row["result"]["physical_time_s"],"wall_seconds":row["wall_seconds"],
        "diagnostic_write_wall_seconds":row.get("diagnostic_write_wall_seconds"),
        "refine_assessment":row["refine_assessment"],"easy_assessment":row["easy_assessment"],"strict_assessment":strict,
        "original_footer_success":row["result"]["success"],"original_footer_tolerance_ml":row["result"]["tolerance_ml"],
        "coarse_quiet_received_ml":coarse["received_ml"],"coarse_quiet_physical_time_s":coarse["physical_time_s"],
        "whole_cycles":[{key:event[key] for key in ("type","settled","pre_physical_time_s","post_physical_time_s","outcome","executed_micro","action_execution_complete") if key in event} for event in whole],
        "post_observation":row["post_observation"],"all_current_and_snapshot_sha_unchanged":True}


def audit_phase1(finalization_file,root=ROOT):
    root=Path(root).resolve();plan=read(root/PLAN_FILE);finalization_file=Path(finalization_file).resolve()
    need(sha(root/PLAN_FILE)==PLAN_SHA and plan["draft"] is False and plan["maximum_gate_profiles"]==3
        and plan["maximum_actual_engineering_cases_including_completed"]==14 and plan["criteria"]==CRITERIA,
        "Original bounded reserve-only preregistration changed")
    receipt=read(finalization_file)
    need(receipt["kind"]=="upstream40_finalization_v1" and receipt["outcome"]=="engineering_gate_failed"
        and receipt["engineering_plan_file"]==PLAN_FILE and receipt["engineering_plan_raw_sha256"]==PLAN_SHA
        and receipt["engineering_runs"]==list(RUNS) and receipt["actual_engineering_cases"]==5
        and receipt["formal_cases"]==receipt["independent_test_cases"]==0 and receipt["no_strategy"] is True
        and receipt["bounds_exhausted_or_gate_failed"] is True,"Phase1 finalization must preserve the failed original5 and no formal success")
    records=[inspect_run(relative,index,root) for index,relative in enumerate(RUNS)]
    need(all(utc(a["completed_at_utc"])<=utc(b["started_at_utc"]) for a,b in zip(records,records[1:])),"Original physics chronology differs")
    need(utc(receipt["created_at_utc"])>max(utc(record["completed_at_utc"]) for record in records),"Finalization predates the last actual attempt")
    return {"kind":"upstream40_bounded_engineering_phase1_v1","complete":True,"pass":True,
        "scope":"independent_complete_failed_engineering_ledger_not_task_success",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"outcome":"engineering_gate_failed",
        "engineering_gate_passed":False,"engineering_cases":5,"engineering_primary_passes":0,
        "formal_cases":0,"validation_cases":0,"independent_test_cases":0,
        "original_maximum_engineering_cases":14,"three_gate_profiles_exhausted":True,
        "all_seen_seed199308_not_independent_conditions":True,"no_strategy":True,"no_default_deployment":True,
        "engineering_plan_file":PLAN_FILE,"engineering_plan_raw_sha256":PLAN_SHA,
        "finalization":{"file":finalization_file.relative_to(root).as_posix(),"raw_sha256":sha(finalization_file)},
        "criteria":CRITERIA,"engineering_runs":records,"all66_older_files_and_gui_unchanged":True,
        "original_sources_footers_assessments_and_failed_attempts_preserved":True,
        "auditor_source_file":HERE+Path(__file__).name,"auditor_source_sha256":sha(__file__),
        "pinned_physical_auditor_sources":AUDITORS}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalization",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();result=audit_phase1(args.finalization)
    with args.output.open("x",encoding="utf8") as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k!="engineering_runs"},indent=2))
