"""Independent evidence and explicit-stop audit for new upstream reserve pilots.

The already used8628 auditor remains immutable. This adapter changes only its
new actor/collector ownership and exact31-source inventory, then adds independent
stop arithmetic, completed-sample retract and pre-treatment evidence checks.
"""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import types


ROOT = Path(__file__).resolve().parents[2]
HERE = "projects/pour_policy_upstream40/"
BASE_FILE = HERE + "audit_pilot.py"
BASE_SHA = "8628f3ae97a3ad29a5da4d90c4a6ba7623c4ad1499f1fb9f2986174862e0a85f"
COLLECTOR = HERE + "run_gate_pilot.py"
COLLECTOR_SHA = "d07b54ca3c3796ac062881a718dc74abb3ca8c01960900b745a5400b53ff5769"
CONTROLLER = HERE + "upstream_gate_control.py"
CONTROLLER_SHA = "8909808e0d5d211ee8abc8b9ed23e60b56c09a3911f7eb89f5a511b1c5fc7bad"
FIXED_COARSE = {"prepare_fraction": 1., "dose_tilt_deg_s": 24.8,
    "return_fraction": 1., "tail_lead_s": .26, "stop_bias_ml": 10., "max_dose_u_accel": 6.}
FIXED_FINE = {"approach_tilt_deg_s": 6., "action_delta_deg": .03,
    "action_tilt_deg_s": .6, "hold_seconds": .1, "backoff_delta_deg": .5,
    "backoff_tilt_deg_s": 4., "anchor_return_tilt_deg_s": 6.,
    "maximum_measurement_hold_s": 1., "quiet_seconds": .25}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON: " + value)
    return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=reject)


def load_base(root=ROOT):
    path = Path(root) / BASE_FILE
    need(sha(path) == BASE_SHA, "Original engineering evidence auditor changed")
    spec = importlib.util.spec_from_file_location("immutable_upstream_engineering_audit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def adapted_base(base):
    """Keep numerical code; one documented source-count expression differs."""
    namespace = dict(base.__dict__)
    namespace.update(__file__=__file__, COLLECTOR=COLLECTOR, COLLECTOR_SHA=COLLECTOR_SHA,
        CONTROLLERS={CONTROLLER: CONTROLLER_SHA}, compare_reference=compare_pre_stop_reference)
    namespace["physical_tools"] = types.FunctionType(base.physical_tools.__code__, namespace,
        base.physical_tools.__name__, base.physical_tools.__defaults__)
    tree = ast.parse(inspect.getsource(base.audit))
    old = ast.parse('29 if controller.startswith("projects/pour_policy_balanced40/") else 30', mode="eval").body
    class Inventory(ast.NodeTransformer):
        count = 0
        def visit_IfExp(self, node):
            if ast.dump(node, include_attributes=False) == ast.dump(old, include_attributes=False):
                self.count += 1
                return ast.copy_location(ast.Constant(31), node)
            return self.generic_visit(node)
    adapter = Inventory()
    tree = ast.fix_missing_locations(adapter.visit(tree))
    need(adapter.count == 1, "Only the exact actor source-inventory expression may change")
    exec(compile(tree, str(Path(__file__)) + "::31_source_inventory_adapter", "exec"), namespace)
    return namespace["audit"], namespace["physical_tools"]


def assert_stop_action(observation, action, reserve):
    need(type(reserve) in (int, float) and math.isfinite(reserve) and 0 <= reserve <= 12,
        "Explicit reserve must remain finite in[0,12]mL")
    need(observation["target_ml"] == 40., "Actual coarse measurement target was relabelled")
    predicted = observation["received_ml"] + observation["inflight_ml"] + max(0., observation["flow_ml_s"]) * .26
    need(math.isfinite(predicted) and abs(action["predicted_final_ml"] - predicted) <= 1e-9,
        "Original received+catchable-inflight+flow*.26 prediction changed")
    need(type(action["stop"]) is bool and action["stop"] == (predicted + 10. + reserve >= 40.),
        "Explicit coarse reserve stop arithmetic differs")
    need(abs(action["remaining_committed_ml"] - (40. - observation["received_ml"] - observation["inflight_ml"])) <= 1e-9
        and action["requested_tilt_deg_s"] == 24.8
        and action["prediction_basis"] == "received_plus_ballistic_catchable_inflight_plus_flow_tail",
        "The original coarse output other than stop was changed")
    return predicted


def stop_math_evidence(row, steps, direct, geometry):
    policy = row["declared_policy"]
    need(set(policy) == {"enable_retry", "first_approach_tilt_deg", "retry_approach_tilt_deg",
        "coarse_dose_tilt_deg_s", "coarse_retract_tilt_deg_s", "coarse_retract_u_accel_cap", "coarse_stop_reserve_ml"}
        and policy["enable_retry"] is True and policy["first_approach_tilt_deg"] == 87.1
        and policy["retry_approach_tilt_deg"] == 87.2 and policy["coarse_dose_tilt_deg_s"] == 24.8
        and policy["coarse_retract_tilt_deg_s"] == 30. and policy["coarse_retract_u_accel_cap"] == 3.,
        "Only declared stop reserve varies with the fixed gentle retract and fine profile")
    reserve = policy["coarse_stop_reserve_ml"]
    params = row["result"]["policy_params"]
    need(all(params[k] == v for k,v in {**FIXED_COARSE, **FIXED_FINE}.items()),
        "A coarse parameter or fine motion/wait changed")
    need(row["target_ml"] == row["result"]["target_ml"] == 40.
        and params["requested_target_ml"] == params["actual_requested_target_ml"] == 40.
        and params["coarse_control_target_offset_ml"] == 0.
        and params["coarse_stop_reserve_ml"] == reserve
        and params["actual_measurement_target_unchanged"] is True
        and params["actual_acceptance_target_unchanged"] is True,
        "Reserve is an explicit STOP intervention, never a new measurement/acceptance target")
    cut = None
    for step, detail in zip(steps, direct):
        observation = step["observation"]
        action = step["action"]["policy"]["coarse_action"]
        predicted = assert_stop_action(observation, action, reserve)
        status = detail["controller_status"]
        need(status["actual_target_ml"] == status["control_target_ml"] == 40.
            and status["control_target_offset_ml"] == 0.
            and status["upstream_gate_controller_source_sha256"] == CONTROLLER_SHA
            and status["coarse_stop_reserve_ml"] == reserve
            and status["explicit_reserve_changes_stop_only"] is True,
            "Actual controller/target/stop metadata differs")
        if cut is None and observation["phase"] == "coarse_fast_retract":
            need(action["stop"] is True, "The first cut was not the declared explicit stop")
            cut = {"physical_time_s":step["physical_time_s"], "source_time":step["source_time"],
                "tilt_deg":observation["tilt_deg"], "received_ml":observation["received_ml"],
                "inflight_ml":observation["inflight_ml"], "flow_ml_s":observation["flow_ml_s"],
                "original_predicted_final_ml":predicted, "original_bias_ml":10.,
                "explicit_reserve_ml":reserve, "stop_lhs_ml":predicted+10.+reserve,
                "actual_requested_target_ml":40.}
    need(cut is not None, "A completed gate pilot must retain its real coarse cut")
    maximum_negative_rate = maximum_positive_rate = maximum_acceleration = 0.
    completed_samples = 0
    for prior, detail in zip(direct, direct[1:]):
        status = prior["controller_status"]
        if status["phase"] != "coarse_fast_retract":
            continue
        segment = status["response_motion_segment"]
        need(segment[6] == "C1_retract_to_78_commit" and abs(segment[3]) <= 3. + 1e-9,
            "Gentle retract must keep its original continuous local acceleration bound")
        maximum_acceleration = max(maximum_acceleration,abs(segment[3]))
        samples = [(prior["physical_time_s"],prior["kinematics"]["joint_position_rad"])]
        samples += [(sample["time_s"],sample["q_rad"]) for sample in detail["kinematics"]["dense_240_hz_samples"]]
        angles = []
        for t,q in samples:
            need(t <= detail["physical_time_s"] + 1e-10, "No future-command samples may be measured as completed motion")
            rotation = (geometry.hand(q) @ geometry.data["hand_to_tube"])[:3,:3]
            angles.append((t,math.degrees(math.atan2(float(rotation[0,2]),float(rotation[2,2])))))
        for a,b in zip(angles,angles[1:]):
            rate=(b[1]-a[1])/(b[0]-a[0])
            maximum_negative_rate=max(maximum_negative_rate,-rate)
            maximum_positive_rate=max(maximum_positive_rate,rate)
            completed_samples += 1
    need(completed_samples > 0 and maximum_negative_rate <= 30. + 1e-4,
        "Actual completed240Hz joint/FK retract exceeds its declared negative angular cap")
    return {"all_coarse_actions_independently_recomputed":len(steps), "coarse_cut":cut,
        "original_six_parameters_unchanged":True,"fine_motion_waits_unchanged":True,
        "actual_requested_and_measured_target_ml":40.,"measurement_target_offset_ml":0.,
        "completed240hz_retract_samples":completed_samples,
        "maximum_completed_negative_retract_tilt_rate_deg_s":maximum_negative_rate,
        "maximum_completed_incoming_positive_tilt_rate_deg_s":maximum_positive_rate,
        "maximum_local_clock_acceleration":maximum_acceleration,
        "negative_cap_does_not_claim_incoming_positive_velocity_is_reset":True,
        "sampled_kinematic_envelope_not_hardware_or_continuous_collision_certificate":True}


def compare_pre_stop_reference(run, row, report, plan, root, ref):
    bindings = plan["config"]["known_reference_sha256"]
    need(len(bindings) >= 4, "Explicit original evidence bindings are required")
    for name, digest in bindings.items():
        need(sha(ref.inside(root,name)) == digest, "Original bound reference changed")
    choices = []
    for name in bindings:
        if "/completed/" in name:
            prior = read(ref.inside(root,name))
            if prior["seed"] == row["seed"]:
                choices.append(("/gentle30_001/" in name,name,prior))
    if not choices:
        return {"verified":False,"scope":"no_matching_prior_condition_not_an_equivalence_claim",
            "bound_original_artifacts_unchanged":True,"seed":row["seed"]}
    _,name,old = max(choices,key=lambda item:item[0])
    old_run=ref.inside(root,name).parents[1]
    action_path=old_run/"traces"/(old["episode_id"]+".steps.jsonl.gz")
    need(action_path.relative_to(root).as_posix() in bindings,"Original raw reference must itself be bound")
    records,error=ref.gz(action_path);need(error is None,"Truncated original reference")
    old_steps=[item for item in records if item["type"]=="step"]
    old_direct=[item for item in records if item["type"]=="direct_step_evidence"]
    cut=next(item["physical_time_s"] for item in report["raw_steps"]
        if item["observation"]["phase"]=="coarse_fast_retract")
    actual=[(a,b) for a,b in zip(report["raw_steps"],report["raw_direct"]) if a["physical_time_s"]<=cut]
    need(len(actual)<=len(old_steps),"Pre-stop reference does not cover the actual intervention")
    for (step,detail),a,b in zip(actual,old_steps,old_direct):
        need(all(step[key]==a[key] for key in ("step","physical_time_s","physics_dt_s","source_time","truth")),
            "Water/source clock differs before the earlier-stop intervention")
        if step["step"]:
            need(step["solver_substeps"]==a["solver_substeps"],"Actual completed substeps differ before the intervention")
        else:
            need(min(step["solver_substeps"],a["solver_substeps"])>=4,"Invalid inherited t0 substep counter")
        need(all(detail[key]==b[key] for key in ("step","physical_time_s","kinematics","partitions","maximum_all_label_spilled_particles")),
            "Completed physical joint/body/water evidence differs before the earlier stop")
        need(all(sample["time_s"]<=cut+1e-10 for sample in detail["kinematics"]["dense_240_hz_samples"]),
            "Pre-stop proof may not contain future treatment commands")
    return {"verified":True,"scope":"completed_physics_through_earlier_stop_before_new_return_command",
        "reference_episode_id":old["episode_id"],"reference_row_sha256":sha(ref.inside(root,name)),
        "reference_action_sha256":sha(action_path),"through_physical_time_s":cut,"completed_logged_frames":len(actual),
        "all_available_logged_water_motion_partitions_equal":True,
        "does_not_claim_whole_action_or_post_equal_after_treatment":True,
        "zero_time_inherited_last_substeps":{"reference":old_steps[0]["solver_substeps"],
            "actual":report["raw_steps"][0]["solver_substeps"],"excluded_before_any_completed_frame_only":True}}


def audit(run,root=ROOT):
    run,root=Path(run).resolve(),Path(root).resolve()
    base=load_base(root);base_audit,physical_tools=adapted_base(base)
    result=base_audit(run,root)
    plan=read(run/"protocol.json")
    stage,physical,unused=physical_tools(root,CONTROLLER)
    ref=physical.load_cpu_reference(root);geometry=ref.Geometry(run,root,plan)
    rows=[json.loads(line,parse_constant=ref.reject_constant) for line in (run/"episodes.jsonl").read_text().splitlines()]
    for row,report in zip(rows,result["episode_reports"]):
        records,error=ref.gz(run/"traces"/(row["episode_id"]+".steps.jsonl.gz"));need(error is None,"Truncated raw action")
        steps=[item for item in records if item["type"]=="step"]
        direct=[item for item in records if item["type"]=="direct_step_evidence"]
        report["explicit_coarse_stop_evidence"]=stop_math_evidence(row,steps,direct,geometry)
        report["pre_stop_reference_equivalence"]=report.pop("known_baseline_equivalence",None)
        if report["pre_stop_reference_equivalence"] is None:
            report["pre_stop_reference_equivalence"]=compare_pre_stop_reference(run,row,
                {"raw_steps":steps,"raw_direct":direct},plan,root,ref)
        if row["seed"]==199308:
            need(report["pre_stop_reference_equivalence"]["verified"],"Known199308 intervention must keep the earlier physical prefix")
    result.update(scope="independent_engineering_physical_identity_and_explicit_stop_audit_not_task_success",
        created_at_utc=datetime.now(timezone.utc).isoformat(),auditor_source_sha256=sha(__file__),
        immutable_engineering_auditor_sha256=BASE_SHA,source_inventory_adapter_only=31)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();result=audit(args.run)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("episode_reports","source_sha256","input_sha256","gui_sha256","protected_file_sha256")},indent=2))
