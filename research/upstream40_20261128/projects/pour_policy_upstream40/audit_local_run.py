"""Independent physical and freeze audit of fresh local-upstream formal stages."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import types


ROOT=Path(__file__).resolve().parents[2]
HERE="projects/pour_policy_upstream40/"
KIND="upstream40_local_retract_closedloop_validation_v2"
SCOPE="independent_physical_motion_mass_and_frozen_formal_stage_not_task_success"
COLLECTOR=HERE+"run_local_test.py"
COLLECTOR_SHA="a634d09de81dfc1d07984363cba202e8080be75f3331342d0a3f058709e7b762"
CONTROLLER=HERE+"upstream_local_control.py"
CONTROLLER_SHA="cd9f492c739390a70197d156a7e43b82eadd849c2a2faf954a7375da1fecea72"
LOCAL_AUDITOR=HERE+"audit_local_pilot.py"
LOCAL_AUDITOR_SHA="922f336fa5a0e1ea658e8b9881df534cdca7c9e9ec2cd7a79f6c4e99a8298a73"
PLAN_FILE=HERE+"experiment_plan_002.json"
ENGINEERING_PLAN=HERE+"engineering_plan_002.json"
ENGINEERING_PLAN_SHA="273f66236670216dff661f2e4af6e56d8f0c0118c481a77682bd011bc9af4cbc"
PROTECTED_FILE=HERE+"proposed_protection.json"
PROTECTED_SHA="1c44d22c9b7263c08115d5771744e5fcae09c00be16774e6b0be028de643c3d0"
TASK={"absolute_tolerance_ml":.5,"deadline_physical_seconds":24.,"home_quiet_frames":12,
    "peak_all_label_spill_particles":1,"post_physical_seconds":2.,"original_strict_relative_tolerance":.001}
VALIDATION=(201101,201102)
TEST=tuple(range(201301,201311))
COUNTS={"validation":4,"test":20}
ARTIFACTS=("protocol.json","summary.json","job_state.json","versions.json","matrix.json","episodes.jsonl","responses.jsonl")
MAPS=("source_sha256","input_sha256","gui_sha256","protected_file_sha256")
FIXED_COARSE={"prepare_fraction":1.,"dose_tilt_deg_s":24.8,"return_fraction":1.,
    "tail_lead_s":.26,"stop_bias_ml":10.,"max_dose_u_accel":6.}
FIXED_FINE={"approach_tilt_deg_s":6.,"action_delta_deg":.03,"action_tilt_deg_s":.6,
    "hold_seconds":.1,"backoff_delta_deg":.5,"backoff_tilt_deg_s":4.,
    "anchor_return_tilt_deg_s":6.,"maximum_measurement_hold_s":1.,"quiet_seconds":.25}


def need(value,message):
    if not value:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read(path):
    def reject(value):raise ValueError("Nonfinite JSON:"+value)
    return json.loads(Path(path).read_text(encoding="utf8"),parse_constant=reject)


def inside(root,name):
    path=(Path(root)/name).resolve()
    need(path.is_relative_to(Path(root).resolve()),"An artifact escapes its declared root")
    return path


def utc(value):
    moment=datetime.fromisoformat(value.replace("Z","+00:00"))
    need(moment.tzinfo is not None,"A freeze/reset needs explicit UTC")
    return moment.astimezone(timezone.utc)


def load_local(root=ROOT):
    path=Path(root)/LOCAL_AUDITOR
    need(sha(path)==LOCAL_AUDITOR_SHA,"Completed local engineering auditor changed")
    spec=importlib.util.spec_from_file_location("immutable_local_engineering_auditor",path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def validate_profiles(profiles):
    need(isinstance(profiles,dict) and set(profiles)=={"baseline","candidate"},"Two explicit frozen profiles required")
    keys={"enable_retry","first_approach_tilt_deg","retry_approach_tilt_deg","coarse_dose_tilt_deg_s",
        "coarse_retract_tilt_deg_s","coarse_retract_u_accel_cap","coarse_stop_reserve_ml"}
    for role,policy in profiles.items():
        need(set(policy)==keys and policy["enable_retry"] is True
            and policy["first_approach_tilt_deg"]==87.1 and policy["retry_approach_tilt_deg"]==87.2
            and policy["coarse_dose_tilt_deg_s"]==24.8,"First/retry/coarse dose or declared profile scope changed")
        if role=="baseline":
            need(policy["coarse_retract_tilt_deg_s"] is None and policy["coarse_retract_u_accel_cap"]==6.
                and policy["coarse_stop_reserve_ml"]==0.,"Baseline is exact legacyNone/6/0")
        else:
            for key,low,high in (("coarse_retract_tilt_deg_s",28.,31.),("coarse_stop_reserve_ml",0.,12.)):
                value=policy[key]
                need(type(value) in (int,float) and math.isfinite(value) and low<=value<=high,"Finite bounded local candidate required")
            need(policy["coarse_retract_u_accel_cap"]==3.,"Local acceleration bound changed")


def validate_matrix(matrix,stage):
    need(matrix["draft"] is False and matrix["stage"]==stage and stage in COUNTS,"Finalized formal stage matrix required")
    validate_profiles(matrix["profiles"])
    cases=matrix["cases"];seeds=VALIDATION if stage=="validation" else TEST
    need(len(cases)==COUNTS[stage] and len({case["case_id"] for case in cases})==len(cases),"Every formal case must remain unique")
    expected=Counter((role,seed) for role in ("baseline","candidate") for seed in seeds)
    need(Counter((case["role"],case["seed"]) for case in cases)==expected,"Fresh paired seed set differs")
    for case in cases:
        need(type(case["seed"]) is int and case["target_ml"]==40.
            and case["candidate_id"]==case["profile_key"]==case["role"]
            and case["policy"]==matrix["profiles"][case["role"]]
            and case["split"]==("test" if stage=="test" else "development"),"A formal role/seed/profile/split was relabelled")
    return cases


def validate_experiment_plan(experiment,root=ROOT):
    path=Path(experiment)/"experiment_plan.json";plan=read(path);digest=sha(path)
    need(sha(root/PLAN_FILE)==digest and plan["kind"]=="upstream40_local_preregistration_v1" and plan["draft"] is False
        and plan["target_ml"]==40. and plan["task"]==TASK and plan["maximum_actual_cases"]==24
        and plan["maximum_engineering_cases"]==21 and plan["initial_engineering_cases"]==5
        and plan["maximum_local_engineering_cases"]==16 and plan["protected_file_count"]==66,
        "Formal24 and initial5/local16 budgets or original task changed")
    need(plan["stages"]["validation"]["cases"]==4 and tuple(plan["stages"]["validation"]["seeds"])==VALIDATION
        and plan["stages"]["test"]["cases"]==20 and tuple(plan["stages"]["test"]["seeds"])==TEST,
        "Fresh validation/test budget or conditions changed")
    need(plan["engineering_plan_file"]==ENGINEERING_PLAN and plan["engineering_plan_raw_sha256"]==ENGINEERING_PLAN_SHA
        and plan["protected_versions_file"]==PROTECTED_FILE and plan["protected_versions_raw_sha256"]==PROTECTED_SHA,
        "Frozen local/old66 manifest bindings differ")
    return plan,digest


def physical_tools(local,root):
    gate=local.load_gate(root);base=gate.load_base(root)
    namespace=dict(base.physical_tools.__globals__)
    namespace.update(COLLECTOR=COLLECTOR,KIND=KIND)
    tool=types.FunctionType(base.physical_tools.__code__,namespace,base.physical_tools.__name__,base.physical_tools.__defaults__)
    stage,physical,episode=tool(root,CONTROLLER)
    retry_globals=dict(stage.__dict__)
    retry_globals.update(CONTROLLER=CONTROLLER,validate_retry_status=validate_retry_status)
    retry=types.FunctionType(stage.retry_bindings.__code__,retry_globals,stage.retry_bindings.__name__,stage.retry_bindings.__defaults__)
    return gate,stage,physical,episode,retry


def validate_retry_status(status,policy,controller_sha,target,profile_id,profile_sha,seed):
    need(controller_sha==CONTROLLER_SHA and status["upstream_local_controller_source_sha256"]==CONTROLLER_SHA
        and status["upstream_local_condition_seed"]==seed and status["condition_seed_provided_by_runner"] is True
        and status["enable_retry"] is True and status["retry_enabled"] is True and status["retry_maximum_cycles"]==2
        and status["retry_first_approach_tilt_deg"]==87.1 and status["retry_second_approach_tilt_deg"]==87.2
        and status["retry_profile_id"]==profile_id and status["retry_profile_sha256"]==profile_sha,
        "Actual actor/fixed angle/profile/seed ownership differs")
    need(status["actual_target_ml"]==status["control_target_ml"]==status["target_ml"]==target==40.
        and status["control_target_offset_ml"]==status["prefix_target_offset_ml"]==0.
        and status["actual_measurement_target_unchanged"] is True,"Actual dose or acceptance target was relabelled")
    params=status["policy_params"]
    need(all(params[key]==value for key,value in {**FIXED_COARSE,**FIXED_FINE}.items())
        and params["maximum_cycles"]==2 and params["enable_retry"] is True
        and params["enable_correction"] is True and params["first_approach_tilt_deg"]==87.1
        and params["retry_approach_tilt_deg"]==87.2 and params["approach_tilt_deg"]==87.1
        and params["requested_target_ml"]==40. and params["condition_seed"]==seed
        and params["retry_actual_deficit_threshold_ml"]==.5 and params["retry_maximum_all_label_peak_spill_particles"]==1
        and params["model_checkpoint_sha256"] is None and params["model_action_menu"] is None
        and params["target_profile_id"]==profile_id and params["target_profile_sha256"]==profile_sha
        and params["all_fine_motion_speeds_fixed"] is True and params["all_other_motion_speeds_fixed"] is True
        and status["response_model_used"] is False,"The fixed finite response strategy/fine actions changed")
    for key in ("coarse_retract_tilt_deg_s","coarse_retract_u_accel_cap","coarse_stop_reserve_ml"):
        need(status[key]==params[key]==policy[key],"An actual local parameter differs from its frozen role")
    count=status["response_cycle_count"]
    starts=[event for event in status["response_events"] if event["type"]=="response_cycle_start"]
    angles=[float(event["approach_tilt_deg"]) for event in starts]
    need(type(count) is int and 0<=count<=2 and count==len(starts)
        and angles==[87.1,87.2][:count] and status["retry_actual_cycle_approach_tilt_degrees"]==angles
        and status["retry_actual_approach_tilt_deg"]==(angles[-1] if angles else None),"Intent was confused with actual first/retry execution")
    received=status["received_ml"]
    need(status["retry_actual_dose_in_closed_band"] is (39.5<=received<=40.5)
        and status["original_strict_actual_dose_in_closed_band"] is (39.96<=received<=40.04),"Primary/strict closed bands were conflated")
    action=status["policy_action"]["coarse_action"]
    predicted=received+status["inflight_ml"]+max(0.,status["flow_ml_s"])*.26
    need(abs(action["predicted_final_ml"]-predicted)<=1e-9
        and action["stop"] is (predicted+10.+policy["coarse_stop_reserve_ml"]>=40.)
        and abs(action["remaining_committed_ml"]-(40.-received-status["inflight_ml"]))<=1e-9
        and action["requested_tilt_deg_s"]==24.8,"Actual explicit stop arithmetic changed")


def verify_inventories(run,protocol,root,plan_digest):
    need(tuple(len(protocol[key]) for key in MAPS)==(31,10,3,66),"Formal31/10/3/66 inventory differs")
    required={COLLECTOR:COLLECTOR_SHA,CONTROLLER:CONTROLLER_SHA,
        HERE+"upstream_control.py":"aee219ffef12b467a36483e87bca12a4d9c44f8528249833fea0ba1871586d84",
        HERE+"upstream_gate_control.py":"8909808e0d5d211ee8abc8b9ed23e60b56c09a3911f7eb89f5a511b1c5fc7bad",
        HERE+"task_score_local.py":"1e9339159f5905555b036e655c4b69e80b022809ca0034544dffe610106774f9"}
    need(all(protocol["source_sha256"].get(key)==value for key,value in required.items())
        and protocol["input_sha256"][PLAN_FILE]==plan_digest
        and protocol["input_sha256"][ENGINEERING_PLAN]==ENGINEERING_PLAN_SHA
        and protocol["input_sha256"][PROTECTED_FILE]==PROTECTED_SHA,"Actual source/plan ownership changed")
    need(sha(root/PROTECTED_FILE)==PROTECTED_SHA and read(root/PROTECTED_FILE)["files_sha256"]==protocol["protected_file_sha256"],
        "Original66 protection inventory changed")
    for category in MAPS:
        for name,digest in protocol[category].items():
            need(sha(inside(root,name))==digest,"A frozen current source/input/GUI/old version changed")
            folder="source_snapshot" if category=="source_sha256" else "input_snapshot" if category=="input_sha256" else None
            if category=="protected_file_sha256" and not any(name in protocol[c] for c in MAPS[:3]):folder="protected_snapshot"
            if folder:need(sha(inside(run/folder,name))==digest,"A frozen snapshot changed")


def freeze_before_reset(experiment,protocol,matrix,records,stage):
    path=experiment/"engineering_selection.json";selection=read(path);selection_sha=sha(path)
    need(selection["kind"]=="upstream40_local_engineering_selection_v1" and selection["engineering_gate_passed"] is True
        and selection["profiles"]==matrix["profiles"] and selection["selected_profile_key"]=="candidate"
        and protocol["engineering_selection_sha256"]==matrix["engineering_selection_sha256"]==selection_sha
        and selection["test_used_for_selection"] is False,"Pre-validation engineering freeze differs")
    for key in MAPS:need(selection[key]==protocol[key],"Formal implementation changed after engineering freeze")
    reset=next(item["reset_started_utc"] for item in records if item["type"]=="effective_direct_sources")
    need(utc(selection["created_at_utc"])<utc(reset),"Engineering freeze must precede the actual SDK reset")
    if stage=="test":
        path=experiment/"fixed_strategy.json";strategy=read(path)
        need(strategy["kind"]=="upstream40_local_frozen_strategy_v1" and strategy["validation_gate_passed"] is True
            and strategy["profiles"]==matrix["profiles"] and strategy["engineering_selection_sha256"]==selection_sha
            and strategy["test_used_for_selection"] is False and matrix["fixed_strategy_sha256"]==sha(path)
            and utc(selection["created_at_utc"])<utc(strategy["created_at_utc"])<utc(reset),
            "Post-validation strategy did not freeze before the actual test reset")
        for key in MAPS:need(strategy[key]==protocol[key],"Test implementation changed after final freeze")
    return reset


def paired_prefix(baseline,candidate):
    cut=min(next(item["physical_time_s"] for item in report["raw_steps"] if item["observation"]["phase"]=="coarse_fast_retract")
        for report in (baseline,candidate))
    pairs=[]
    for report in (baseline,candidate):pairs.append([(step,detail) for step,detail in zip(report["raw_steps"],report["raw_direct"]) if step["physical_time_s"]<=cut])
    need(len(pairs[0])==len(pairs[1]),"Paired pre-stop prefix coverage differs")
    for (a,ad),(b,bd) in zip(*pairs):
        need(all(a[key]==b[key] for key in ("step","physical_time_s","physics_dt_s","source_time","truth")),"Paired actual water differs before intervention")
        if a["step"]:need(a["solver_substeps"]==b["solver_substeps"],"Actual completed adaptive substeps differ before intervention")
        else:need(min(a["solver_substeps"],b["solver_substeps"])>=4,"Only inherited diagnostic t0 counter may differ")
        need(all(ad[key]==bd[key] for key in ("step","physical_time_s","kinematics","partitions","maximum_all_label_spilled_particles")),
            "Paired completed joints/body/partitions differ before intervention")
        need(all(sample["time_s"]<=cut+1e-10 for sample in ad["kinematics"]["dense_240_hz_samples"]
            +bd["kinematics"]["dense_240_hz_samples"]),"A future treatment command entered the prefix proof")
    return {"verified":True,"scope":"completed_pre_earlier_coarse_stop_not_equal_posttreatment_anchor_or_wholecycle",
        "through_physical_time_s":cut,"completed_logged_frames":len(pairs[0]),
        "all_available_logged_water_motion_partitions_equal":True,
        "zero_time_inherited_last_substeps":{"baseline":pairs[0][0][0]["solver_substeps"],
            "candidate":pairs[1][0][0]["solver_substeps"],"excluded_before_any_completed_frame_only":True}}


def original_action_records(run,row,ref):
    name="traces/"+row["episode_id"]+".steps.jsonl.gz"
    need(name in row["artifacts"],"Original row must bind its named actual action")
    records,error=ref.gz(Path(run)/name)
    need(error is None,"Truncated original action")
    return records


def audit_stage(run,stage,*,root=ROOT):
    run,root=Path(run).resolve(),Path(root).resolve();experiment=run.parent
    parent_plan,parent_digest=validate_experiment_plan(experiment,root)
    protocol,summary,job,matrix=(read(run/name) for name in ("protocol.json","summary.json","job_state.json","matrix.json"))
    need(summary["complete"] is True and job["state"]=="complete" and job["pid"] is None
        and not (run/"worker.lock").exists(),"Require completed exited formal worker")
    cases=validate_matrix(matrix,stage)
    need(protocol["kind"]==summary["kind"]==KIND and protocol["matrix"]==matrix
        and protocol["collector_source"]==COLLECTOR and protocol["controller_source"]==CONTROLLER
        and protocol["matrix_raw_sha256"]==sha(run/"matrix.json")
        and protocol["protocol_id"]==summary["protocol_id"]==signature({k:v for k,v in protocol.items() if k!="protocol_id"})
        and protocol["experiment_plan_sha256"]==matrix["experiment_plan_sha256"]==parent_digest,
        "Original formal protocol/matrix/preregistration identity changed")
    verify_inventories(run,protocol,root,parent_digest)
    profile=read(inside(root,matrix["profile_file"]))
    need(profile["kind"]=="upstream40_local_explicit_profiles_v1" and profile["profiles"]==matrix["profiles"]==protocol["profiles"]
        and sha(inside(root,matrix["profile_file"]))==protocol["profile_raw_sha256"]
        ==protocol["input_sha256"][matrix["profile_file"]],"Frozen profile values or actual raw input changed")
    local=load_local(root);gate,parent,physical,episode,retry=physical_tools(local,root)
    ref=physical.load_cpu_reference(root);geometry=ref.Geometry(run,root,protocol)
    rows=[json.loads(line,parse_constant=ref.reject_constant) for line in (run/"episodes.jsonl").read_text().splitlines()]
    need(len(rows)==COUNTS[stage]==summary["episodes"] and [row["episode_id"] for row in rows]==[case["case_id"] for case in cases],
        "Every original formal case must remain in its declared order")
    fingerprint=hashlib.sha256(json.dumps({"sources":protocol["source_sha256"],"inputs":protocol["input_sha256"],"spacing":.0027},sort_keys=True).encode()).hexdigest()
    reports=[];raw={};sidecars={};artifacts={}
    for row,case in zip(rows,cases):
        need(row["stage"]==stage and row["role"]==case["role"] and row["seed"]==case["seed"]
            and row["candidate_id"]==row["profile_key"]==case["profile_key"] and row["split"]==case["split"]
            and row["declared_policy"]==case["policy"] and row["physics_fingerprint"]==fingerprint
            and read(run/"completed"/(row["episode_id"]+".json"))==row,"Actual condition/sidecar/fingerprint differs")
        report=episode(run,row,protocol,geometry,ref)
        records=original_action_records(run,row,ref)
        reset=freeze_before_reset(experiment,protocol,matrix,records,stage)
        audited=physical.audit_post(run,row,report,ref)
        for field,tol in (("refine_assessment",.5),("easy_assessment",1.)):
            need(row[field]==parent.tolerance_assessment(row["result"],audited["strict_assessment"],tol),"Independent actual closed-dose criteria differ")
            audited[field]=row[field]
        audited["actual_retry_evidence"]=retry(row,report,protocol,physical.parent,geometry,profile)
        for item in ref.gz(run/report["post_name"])[0] if report["post_name"] in row["artifacts"] else []:
            validate_retry_status(item["controller_status"],case["policy"],CONTROLLER_SHA,40.,profile["profile_id"],
                protocol["profile_raw_sha256"],row["seed"])
            need(item["controller_status"].get("prefix_anchor_observation")==row["status"].get("prefix_anchor_observation"),
                "Original coarse anchor changed during post")
        if row["role"]=="candidate":
            local.local_policy_metadata(row,report["raw_direct"])
            audited["explicit_coarse_stop_evidence"]=local.adapted_stop_audit(gate)(row,report["raw_steps"],report["raw_direct"],geometry)
        else:
            for step in report["raw_steps"]:gate.assert_stop_action(step["observation"],step["action"]["policy"]["coarse_action"],0.)
            audited["explicit_coarse_stop_evidence"]={"all_coarse_actions_independently_recomputed":len(report["raw_steps"]),
                "legacy_None6_reserve0_exact_profile":True,"declared_negative_retract_cap_deg_s":None,
                "actual_requested_and_measured_target_ml":40.,"measurement_target_offset_ml":0.}
        audited.update(stage=stage,role=row["role"],seed=row["seed"],profile_key=row["profile_key"],candidate_id=row["candidate_id"],
            declared_policy=row["declared_policy"],actual_reset_started_utc=reset)
        reports.append(audited);raw[row["role"],row["seed"]]=report
        sidecars[row["episode_id"]]=sha(run/"completed"/(row["episode_id"]+".json"));artifacts.update(row["artifacts"])
    need({path.stem for path in (run/"completed").glob("*.json")}=={row["episode_id"] for row in rows}
        and {path.relative_to(run).as_posix() for path in (run/"traces").glob("*.jsonl.gz")}==set(artifacts),"An extra, partial or unjournaled attempt was omitted")
    samples=[sample for row in rows for sample in row["response_samples"]]
    actual_samples=[json.loads(line) for line in (run/"responses.jsonl").read_text().splitlines()]
    need(samples==actual_samples and summary["response_samples"]==len(samples) and summary["responses_sha256"]==sha(run/"responses.jsonl"),
        "Original response samples were filtered or rewritten")
    for name,field in (("refine_task_passes","refine_assessment"),("easy_task_passes","easy_assessment"),("strict_task_passes","strict_assessment")):
        need(summary[name]==sum(row[field]["feasible"] for row in rows),"Original summary task counts differ")
    need(summary["new_goal_policy_trained"] is False and summary["gui_deployment"] is False,"No neural policy or automatic GUI deployment was authorized")
    pairs=[]
    for seed in VALIDATION if stage=="validation" else TEST:pairs.append({"seed":seed,**paired_prefix(raw["baseline",seed],raw["candidate",seed])})
    baselines_valid=all(report["strict_assessment"]["valid_evidence"] for report in reports if report["role"]=="baseline")
    gate_passed=bool(baselines_valid and all(report["refine_assessment"]["feasible"] for report in reports if report["role"]=="candidate"))
    return {"kind":KIND,"complete":True,"pass":True,"scope":SCOPE,"stage":stage,"complete_experiment":False,
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"protocol_id":protocol["protocol_id"],
        "experiment_plan_sha256":parent_digest,"episodes_audited":len(rows),"validation_gate_passed":gate_passed if stage=="validation" else None,
        "all_baseline_valid_comparators":baselines_valid,"profiles":matrix["profiles"],
        "source_sha256":protocol["source_sha256"],"input_sha256":protocol["input_sha256"],"gui_sha256":protocol["gui_sha256"],
        "protected_file_sha256":protocol["protected_file_sha256"],"all_current_and_snapshot_sha_unchanged":True,
        "refine_task_passes":summary["refine_task_passes"],"easy_task_passes":summary["easy_task_passes"],
        "original_strict_task_passes":summary["strict_task_passes"],"episode_reports":reports,
        "paired_pre_stop_equivalence":pairs,"completed_sidecar_sha256":sidecars,"raw_artifact_sha256":artifacts,
        "input_artifact_sha256":{name:sha(run/name) for name in ARTIFACTS},
        "auditor_source_file":HERE+Path(__file__).name,"auditor_source_sha256":sha(__file__),
        "pinned_local_engineering_auditor_sha256":LOCAL_AUDITOR_SHA,"old20_and30_versions_unchanged":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run","--experiment",dest="experiment",type=Path,required=True)
    parser.add_argument("--stage",choices=tuple(COUNTS),required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();result=audit_stage(args.experiment/args.stage,args.stage)
    snapshot=args.output.parent/"audit_source_snapshot";snapshot.mkdir(parents=True,exist_ok=True)
    raw=Path(__file__).read_bytes();saved=snapshot/("audit_local_run_"+hashlib.sha256(raw).hexdigest()+".py")
    if saved.exists():need(saved.read_bytes()==raw,"Independent audit implementation snapshot changed")
    else:
        with saved.open("xb") as stream:stream.write(raw)
    with args.output.open("x",encoding="utf8") as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in (*MAPS,"episode_reports","raw_artifact_sha256","completed_sidecar_sha256")},indent=2))
