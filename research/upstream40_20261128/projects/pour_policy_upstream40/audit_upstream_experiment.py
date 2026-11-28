"""Independent combined ledger, selection and freeze audit; integrity is not success."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


ROOT=Path(__file__).resolve().parents[2]
HERE="projects/pour_policy_upstream40/"
KIND="upstream40_combined_retract_stop_study_v1"
STAGE_FILE=HERE+"audit_local_run.py"
STAGE_SHA="219f87c8b64b9e12666f6c280b73fec1fe3aff34d1173465213f224c19f4e66f"
PHASE1_FILE=HERE+"audit_engineering_phase1.py"
PHASE1_SHA="154db8486f1aa523c9bb84e29029b44c17e36c8272d23896183a508668ccbfa3"
LOCAL_FILE=HERE+"audit_local_pilot.py"
LOCAL_SHA="922f336fa5a0e1ea658e8b9881df534cdca7c9e9ec2cd7a79f6c4e99a8298a73"
SELECTOR_FILE=HERE+"select_local_and_freeze.py"
SELECTOR_SHA="9e3b254d007fab82b079fc29c04ce9f579652e09177adea1fd02d4f5dd3a3cdf"
PLAN_SHA="95f48c1579feaa6e0ede298ea5fb361841b50aa2f6f95f68238bbd244104e6a3"
MAPS=("source_sha256","input_sha256","gui_sha256","protected_file_sha256")
TOP5=("protocol.json","summary.json","job_state.json","versions.json","episodes.jsonl")
KNOWN=(199308,197304,198304,198403)


def need(condition,message):
    if not condition:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):raise ValueError("Nonfinite JSON:"+value)
    return json.loads(Path(path).read_text(encoding="utf8"),parse_constant=reject)


def inside(root,name):
    path=(Path(root)/name).resolve()
    need(path.is_relative_to(Path(root).resolve()),"Evidence escaped its workspace")
    return path


def utc(value):
    result=datetime.fromisoformat(value.replace("Z","+00:00"))
    need(result.tzinfo is not None,"Explicit freeze/reset timezone required")
    return result.astimezone(timezone.utc)


def load(name,relative,digest,root=ROOT):
    path=Path(root)/relative;need(sha(path)==digest,"Pinned independent posthoc source changed:"+relative)
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


def actual_closed_assessments(row,report):
    result=row["result"];strict=row["strict_assessment"]
    need(report["strict_assessment"]==strict and result["target_ml"]==row["target_ml"]==40.,"Independent original-target assessment differs")
    dose=result["received_ml"]
    need(type(dose) in (int,float) and math.isfinite(dose) and type(result["physical_time_s"]) in (int,float)
        and math.isfinite(result["physical_time_s"]),"Every actual result must be finite")
    peak=strict["maximum_all_label_spilled_particles"]
    need(type(peak) is int and peak>=0 and strict["spill_passed"] is (peak<=1),"All-label peak grain evidence differs")
    for field,tolerance in (("strict_assessment",.04),("refine_assessment",.5),("easy_assessment",1.)):
        observed=row[field]
        passed=40.-tolerance<=dose<=40.+tolerance
        feasible=bool(strict["valid_evidence"] and passed and strict["full_home_within_deadline"]
            and strict["spill_passed"] and strict["no_late_dose_change"])
        need(observed==report[field] and observed["dose_passed"] is passed and observed["feasible"] is feasible
            and observed["tolerance_ml"]==tolerance,"A closed actual dose criterion was rounded or relabelled")


def current_snapshots(protocol,run,root,counts):
    need(tuple(len(protocol[key]) for key in MAPS)==counts,"Authentic phase-specific source/input inventory counts differ")
    for category in MAPS:
        for name,digest in protocol[category].items():
            need(sha(inside(root,name))==digest,"An original current source/input/GUI/protected file changed")
            folder="source_snapshot" if category=="source_sha256" else "input_snapshot" if category=="input_sha256" else None
            if category=="protected_file_sha256" and not any(name in protocol[key] for key in MAPS[:3]):folder="protected_snapshot"
            if folder:need(sha(inside(run/folder,name))==digest,"An original source/input/protected snapshot changed")


def inspect_original_run(relative,phase,auditor_file,auditor_sha,counts,root=ROOT):
    run=inside(root,relative);formal=phase in ("validation","test")
    audit_file="audit.json" if formal else "independent_audit.json"
    protocol,summary,job,audit=(read(run/name) for name in ("protocol.json","summary.json","job_state.json",audit_file))
    need(summary["complete"] is True and job["state"]=="complete" and job["pid"] is None
        and not (run/"worker.lock").exists(),"An actual worker remains incomplete or active")
    need(sha(inside(root,auditor_file))==auditor_sha and audit["complete"] is True and audit["pass"] is True
        and audit["auditor_source_sha256"]==auditor_sha and audit["protocol_id"]==protocol["protocol_id"]==summary["protocol_id"],
        "The original independent physical audit is missing or changed")
    top=tuple(load("combined_stage_definition",STAGE_FILE,STAGE_SHA,root).ARTIFACTS) if formal else TOP5
    need(set(audit["input_artifact_sha256"])==set(top),"Original5/7 top-level evidence bindings differ")
    for filename,digest in audit["input_artifact_sha256"].items():need(sha(run/filename)==digest,"A completed audited artifact changed")
    current_snapshots(protocol,run,root,counts)
    for key in MAPS:need(audit[key]==protocol[key],"Audit/source inventory differs from original protocol")
    rows=[json.loads(line) for line in (run/"episodes.jsonl").read_text(encoding="utf8").splitlines()]
    need(len(rows)==len({row["episode_id"] for row in rows})==summary["episodes"]==audit["episodes_audited"],
        "An actual case was omitted or repeated")
    reports={report["episode_id"]:report for report in audit["episode_reports"]}
    need(set(reports)=={row["episode_id"] for row in rows},"Every actual row needs its independent evidence report")
    sidecars={};artifacts={}
    for row in rows:
        need(read(run/"completed"/(row["episode_id"]+".json"))==row,"Completed sidecar differs from original journal")
        actual_closed_assessments(row,reports[row["episode_id"]])
        sidecars[row["episode_id"]]=sha(run/"completed"/(row["episode_id"]+".json"))
        for name,digest in row["artifacts"].items():need(sha(inside(run,name))==digest,"Original raw action/post/identity artifact changed")
        artifacts.update(row["artifacts"])
        need(utc(row["started_at_utc"])<utc(row["completed_at_utc"])<utc(audit["created_at_utc"]),"Actual completion/audit chronology differs")
    need({path.stem for path in (run/"completed").glob("*.json")}==set(reports)
        and {path.relative_to(run).as_posix() for path in (run/"traces").glob("*.jsonl.gz")}
        =={name for name in artifacts if name.startswith("traces/")},"An extra or unjournaled raw attempt was hidden")
    record={"run":relative,"stage":phase,"phase":"initial_engineering" if phase=="engineering_phase1" else "local_engineering" if phase=="engineering_local" else phase,
        "audit_file":audit_file,"audit_sha256":sha(run/audit_file),"auditor_source_file":auditor_file,"auditor_source_sha256":auditor_sha,
        "protocol_id":protocol["protocol_id"],"input_artifact_sha256":audit["input_artifact_sha256"],
        "completed_sidecar_sha256":sidecars,"raw_artifact_sha256":artifacts,
        **{key:protocol[key] for key in MAPS},"episode_reports":audit["episode_reports"]}
    return {"record":record,"rows":rows,"protocol":protocol,"audit":audit}


def first_joint_profile(local_runs):
    groups=[];indices={}
    for run in local_runs:
        config=run["protocol"]["config"];index=config["local_profile_index"]
        need(type(index) is int and 1<=index<=4,"The local profile index must remain within bounded1..4")
        for row in run["rows"]:
            key=json.dumps(row["declared_policy"],sort_keys=True,allow_nan=False)
            if key not in indices:indices[key]=len(groups);groups.append({"policy":row["declared_policy"],"index":index,"rows":[]})
            group=groups[indices[key]]
            need(group["index"]==index,"One local policy was relabelled as multiple profile attempts")
            group["rows"].append(row)
    need(len(groups)<=4,"The bounded local four-profile search expanded")
    selected=None
    for group in groups:
        rows=group["rows"]
        need(len(rows)==len({row["seed"] for row in rows}) and rows[0]["seed"]==199308
            and all(row["seed"] in KNOWN for row in rows),"A known condition was omitted/repeated or relabelled independent")
        if len(rows)>1:
            need(rows[0]["refine_assessment"]["feasible"] is True and len(rows)==4
                and {row["seed"] for row in rows}==set(KNOWN),"Remaining known cases require their passing first check and all three actual attempts")
        if len(rows)==4 and all(row["refine_assessment"]["feasible"] for row in rows):
            need(selected is None,"Only the first all-four successful profile may be selected")
            selected=group
        elif selected is not None:raise ValueError("An extra profile was tested after the first all-four success")
    return selected


def checkpoint_metadata(path):
    value=read(path)
    return {"file":Path(path).name,"sha256":sha(path),"kind":value["kind"],"created_at_utc":value["created_at_utc"]}


def verify_selection(experiment,plan,local_runs,selected,formal_inventory,root):
    path=experiment/"engineering_selection.json";selection=read(path)
    need(sha(root/SELECTOR_FILE)==SELECTOR_SHA and selection["selector_source_sha256"]==SELECTOR_SHA
        and selection["kind"]=="upstream40_local_engineering_selection_v1"
        and selection["experiment_plan_sha256"]==PLAN_SHA and selection["engineering_gate_passed"] is True
        and selection["selected_profile_key"]=="candidate" and selection["profiles"]["candidate"]==selected["policy"]
        and selection["validation_used_for_selection"] is False and selection["test_used_for_selection"] is False
        and selection["selected_first_all_four_seen_success_not_fastest_posthoc_profile"] is True,
        "The first all-four engineering choice was retuned or reselected")
    stage=load("selection_stage_guards",STAGE_FILE,STAGE_SHA,root);stage.validate_profiles(selection["profiles"])
    for key in MAPS:need(selection[key]==formal_inventory[key],"Formal implementation changed after engineering freeze")
    need(selection["selected_coarse_stop_reserve_ml"]==selected["policy"]["coarse_stop_reserve_ml"]
        and selection["selected_coarse_retract_tilt_deg_s"]==selected["policy"]["coarse_retract_tilt_deg_s"]
        and selection["actual_phase1_cases"]==5 and selection["actual_local_engineering_cases"]==sum(len(run["rows"]) for run in local_runs),
        "Selected coupled parameters or authentic engineering counts changed")
    sources=local_runs[-1]["protocol"]["source_sha256"]
    need(selection["selected_engineering_source_sha256"]==sources,"Engineering source32 map was rewritten as formal31")
    common=set(sources)&set(formal_inventory["source_sha256"])
    need(len(common)==29 and all(sources[name]==formal_inventory["source_sha256"][name] for name in common),
        "The different engineering/formal harnesses must retain their shared29 actual dependencies")
    need(utc(selection["created_at_utc"])>max(utc(run["audit"]["created_at_utc"]) for run in local_runs),
        "Engineering choice predates its independent audits")
    return selection


def audit_experiment(experiment,finalization=None,root=ROOT):
    experiment,root=Path(experiment).resolve(),Path(root).resolve()
    stage=load("frozen_local_stage_audit",STAGE_FILE,STAGE_SHA,root)
    plan,digest=stage.validate_experiment_plan(experiment,root)
    need(digest==PLAN_SHA,"Final local formal preregistration changed")
    phase1=load("frozen_phase1_ledger_audit",PHASE1_FILE,PHASE1_SHA,root)
    phase1_path=inside(root,plan["phase1_audit_file"]);phase1_audit=read(phase1_path)
    receipt_path=inside(root,plan["phase1_finalization_file"])
    need(sha(phase1_path)==plan["phase1_audit_raw_sha256"] and sha(receipt_path)==plan["phase1_finalization_raw_sha256"]
        and phase1_audit["complete"] is True and phase1_audit["pass"] is True
        and phase1_audit["auditor_source_sha256"]==PHASE1_SHA and phase1_audit["engineering_cases"]==5
        and phase1_audit["engineering_primary_passes"]==0 and phase1_audit["formal_cases"]==0
        and plan["phase1_runs"]==list(phase1.RUNS),"The original failed five-case phase must remain finalized and distinct")
    runs=[]
    for index,name in enumerate(plan["phase1_runs"]):
        source=HERE+("audit_pilot.py" if index<2 else "audit_gate_pilot.py")
        counts=(29 if index==0 else 30 if index==1 else 31,8,3,66)
        runs.append(inspect_original_run(name,"engineering_phase1",source,phase1.AUDITORS[source],counts,root))
    local_names=plan["local_engineering_runs"]
    need(isinstance(local_names,list) and len(local_names)==len(set(local_names)) and local_names,
        "Every actual local run must remain in chronological order")
    local_runs=[inspect_original_run(name,"engineering_local",LOCAL_FILE,LOCAL_SHA,(32,9,3,66),root) for name in local_names]
    runs.extend(local_runs)
    local_rows=[row for run in local_runs for row in run["rows"]]
    need(len(local_rows)<=16 and len(local_rows)==plan["actual_local_engineering_cases_before_formal"]
        and len(local_rows)+5==plan["actual_engineering_cases_before_formal"],"The actual engineering budget/count differs")
    chronological=[row for run in runs for row in run["rows"]]
    need(all(utc(a["completed_at_utc"])<=utc(b["started_at_utc"]) for a,b in zip(chronological,chronological[1:])),
        "Engineering attempts were reordered or overlapped")
    selected=first_joint_profile(local_runs)
    actual_stages=[name for name in ("validation","test") if (experiment/name).exists()]
    need(actual_stages in ([],["validation"],["validation","test"]),"Test cannot precede validation or omit it")
    final_record=None
    if not actual_stages:
        need(finalization is not None and selected is None,"Completed engineering-only stop requires a failed gate and explicit finalization")
        receipt=read(finalization)
        need(receipt["outcome"]=="local_engineering_gate_failed" and receipt["independent_test_cases"]==0,
            "Unrun independent conditions cannot become test results")
        outcome="engineering_gate_failed";selection=None;formal_inventory=None;models={}
        final_record={"file":Path(finalization).resolve().relative_to(root).as_posix(),"sha256":sha(finalization)}
    else:
        need(selected is not None,"Fresh formal data may start only after all four known cases jointly pass")
        formal_runs=[inspect_original_run((experiment/name).relative_to(root).as_posix(),name,STAGE_FILE,STAGE_SHA,(31,10,3,66),root)
            for name in actual_stages]
        runs.extend(formal_runs);formal_inventory=formal_runs[0]["protocol"]
        selection=verify_selection(experiment,plan,local_runs,selected,formal_inventory,root)
        for run in formal_runs:
            need(run["audit"]["experiment_plan_sha256"]==PLAN_SHA,"Formal stage lost its preregistration")
            for key in MAPS:need(run["protocol"][key]==formal_inventory[key],"Formal stage implementation or static input changed")
            for report in run["audit"]["episode_reports"]:
                need(utc(selection["created_at_utc"])<utc(report["actual_reset_started_utc"]),"Selection did not precede an actual fresh reset")
        validation=formal_runs[0]
        valid_baselines=all(row["strict_assessment"]["valid_evidence"] for row in validation["rows"] if row["role"]=="baseline")
        candidate_gate=all(row["refine_assessment"]["feasible"] for row in validation["rows"] if row["role"]=="candidate")
        need(validation["audit"]["validation_gate_passed"] is bool(valid_baselines and candidate_gate),"Validation gate was not independently recomputed")
        models={"engineering_selection.json":sha(experiment/"engineering_selection.json")}
        if len(formal_runs)==1:
            need(not (experiment/"fixed_strategy.json").exists() and finalization is not None and not(valid_baselines and candidate_gate),
                "Validation-only completion requires a failed gate, no strategy and an explicit stop receipt")
            receipt=read(finalization)
            need(receipt["outcome"]=="validation_gate_failed" and receipt["independent_test_cases"]==0,
                "Validation failure cannot produce a claimed independent test")
            outcome="validation_gate_failed";final_record={"file":Path(finalization).resolve().relative_to(root).as_posix(),"sha256":sha(finalization)}
        else:
            need(valid_baselines and candidate_gate,"Frozen tests require the actual validation gate")
            strategy=read(experiment/"fixed_strategy.json");models["fixed_strategy.json"]=sha(experiment/"fixed_strategy.json")
            need(strategy["kind"]=="upstream40_local_frozen_strategy_v1" and strategy["validation_gate_passed"] is True
                and strategy["profiles"]==selection["profiles"] and strategy["engineering_selection_sha256"]==models["engineering_selection.json"]
                and strategy["selector_source_sha256"]==SELECTOR_SHA and strategy["test_used_for_selection"] is False
                and strategy["validation_proof"]["audit_sha256"]==validation["record"]["audit_sha256"]
                and utc(strategy["created_at_utc"])>utc(validation["audit"]["created_at_utc"]),"Post-validation strategy was retuned or not frozen after actual validation")
            for key in MAPS:need(strategy[key]==selection[key],"Final strategy changed source/input/GUI/protected inventories")
            for report in formal_runs[1]["audit"]["episode_reports"]:
                need(utc(strategy["created_at_utc"])<utc(report["actual_reset_started_utc"]),"Strategy freeze did not precede every actual test reset")
            outcome="completed_frozen_test"
    fresh_path=inside(root,plan["fresh_seed_scan_file"]);fresh=read(fresh_path)
    need(sha(fresh_path)==plan["fresh_seed_scan_raw_sha256"] and fresh["collisions"]==[]
        and fresh["planned_validation_seeds"]==list(stage.VALIDATION) and fresh["planned_test_seeds"]==list(stage.TEST),
        "Seen engineering conditions were relabelled fresh validation/test")
    counts={name:sum(len(run["rows"]) for run in runs if run["record"]["stage"]==name)
        for name in ("engineering_phase1","engineering_local","validation","test")}
    need(counts["engineering_phase1"]==5 and counts["validation"] in (0,4) and counts["test"] in (0,20),"Actual denominators differ")
    records=[run["record"] for run in runs]
    formal=[run for run in runs if run["record"]["stage"] in ("validation","test")]
    return {"kind":KIND,"complete":True,"pass":True,"scope":"independent_complete_engineering_formal_ledger_selection_physics_and_freeze_not_task_success",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"outcome":outcome,"runs":records,
        "engineering_runs":[record for record in records if record["stage"] in ("engineering_phase1","engineering_local")],
        "actual_case_counts":counts,"total_actual_cases":sum(counts.values()),
        "actual_formal_stages":actual_stages,"stage_artifact_sha256":{run["record"]["stage"]:{**run["record"]["input_artifact_sha256"],"audit.json":run["record"]["audit_sha256"]} for run in formal},
        "formal_episode_reports":[report for run in formal for report in run["audit"]["episode_reports"]],
        "experiment_plan_file":HERE+"experiment_plan_002.json","experiment_plan_sha256":PLAN_SHA,
        "model_sha256":models,"engineering_selection":checkpoint_metadata(experiment/"engineering_selection.json") if "engineering_selection.json" in models else None,
        "fixed_strategy":checkpoint_metadata(experiment/"fixed_strategy.json") if "fixed_strategy.json" in models else None,
        "phase1_finalization":{"file":plan["phase1_finalization_file"],"sha256":sha(receipt_path)},
        "phase1_independent_audit":{"file":plan["phase1_audit_file"],"sha256":sha(phase1_path)},"finalization":final_record,
        "engineering_gate_passed":selected is not None,"selected_policy":selected["policy"] if selected else None,
        "formal_source_sha256":formal_inventory["source_sha256"] if formal_inventory else None,
        "formal_input_sha256":formal_inventory["input_sha256"] if formal_inventory else None,
        "all66_protected_files_and_old_GUI_unchanged":True,"all_original_failures_and_micro_skips_retained":True,
        "fixed_policy_not_selected_from_test":True,"all_continuous_goals_guaranteed":False,"default_gui_deployment":False,
        "paired_pre_stop_equivalence":[{**proof,"stage":run["record"]["stage"]} for run in formal for proof in run["audit"]["paired_pre_stop_equivalence"]],
        "auditor_source_file":HERE+Path(__file__).name,"auditor_source_sha256":sha(__file__),
        "pinned_independent_sources":{STAGE_FILE:STAGE_SHA,PHASE1_FILE:PHASE1_SHA,LOCAL_FILE:LOCAL_SHA,SELECTOR_FILE:SELECTOR_SHA}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run","--experiment",dest="experiment",type=Path,required=True)
    parser.add_argument("--finalization",type=Path);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();result=audit_experiment(args.experiment,args.finalization)
    with args.output.open("x",encoding="utf8") as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("runs","engineering_runs","formal_episode_reports","formal_source_sha256","formal_input_sha256")},indent=2))
