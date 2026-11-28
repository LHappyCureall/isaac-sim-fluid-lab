"""New independent audit for the separately preregistered local retract phase.

Used audit sources8628/e798 remain immutable. Their original physical/numerical
math is reused with explicit new ownership/counts and the declared28..31deg/s
negative retract cap. All changed expressions are exact AST allowlists.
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


ROOT=Path(__file__).resolve().parents[2]
HERE="projects/pour_policy_upstream40/"
GATE_AUDITOR=HERE+"audit_gate_pilot.py"
GATE_AUDITOR_SHA="e798f3bacca88c34d14597846a03ee5b65e1124c50c6a01ca1c3a921fc77b483"
COLLECTOR=HERE+"run_local_pilot.py"
COLLECTOR_SHA="43f2114d3a96a011a11b759ab75f9032e43bca22f3273d68c3650bcf8ec4e8b3"
CONTROLLER=HERE+"upstream_local_control.py"
CONTROLLER_SHA="cd9f492c739390a70197d156a7e43b82eadd849c2a2faf954a7375da1fecea72"
PLAN_FILE=HERE+"engineering_plan_002.json"
PLAN_SHA="273f66236670216dff661f2e4af6e56d8f0c0118c481a77682bd011bc9af4cbc"
KIND="upstream40_local_engineering_pilot_v1"
KNOWN_SEEDS=(199308,197304,198304,198403)


def need(condition,message):
    if not condition:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):raise ValueError("Nonfinite JSON:"+value)
    return json.loads(Path(path).read_text(encoding="utf8"),parse_constant=reject)


def utc(value):
    result=datetime.fromisoformat(value.replace("Z","+00:00"))
    need(result.tzinfo is not None,"Explicit UTC timezone required")
    return result.astimezone(timezone.utc)


def load_gate(root=ROOT):
    path=Path(root)/GATE_AUDITOR
    need(sha(path)==GATE_AUDITOR_SHA,"Prior completed gate auditor changed")
    spec=importlib.util.spec_from_file_location("immutable_explicit_stop_audit",path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def adapted_physical_audit(gate):
    base=gate.load_base()
    namespace=dict(base.__dict__)
    namespace.update(__file__=__file__,KIND=KIND,COLLECTOR=COLLECTOR,COLLECTOR_SHA=COLLECTOR_SHA,
        CONTROLLERS={CONTROLLER:CONTROLLER_SHA},compare_reference=gate.compare_pre_stop_reference)
    namespace["physical_tools"]=types.FunctionType(base.physical_tools.__code__,namespace,
        base.physical_tools.__name__,base.physical_tools.__defaults__)
    tree=ast.parse(inspect.getsource(base.audit))
    source_count=ast.parse('29 if controller.startswith("projects/pour_policy_balanced40/") else 30',mode="eval").body
    input_count=ast.parse('len(plan["input_sha256"]) == 8',mode="eval").body
    class Inventory(ast.NodeTransformer):
        sources=inputs=0
        def visit_IfExp(self,node):
            if ast.dump(node,include_attributes=False)==ast.dump(source_count,include_attributes=False):
                self.sources+=1;return ast.copy_location(ast.Constant(32),node)
            return self.generic_visit(node)
        def visit_Compare(self,node):
            if ast.dump(node,include_attributes=False)==ast.dump(input_count,include_attributes=False):
                self.inputs+=1
                return ast.copy_location(ast.parse('len(plan["input_sha256"]) == 9',mode="eval").body,node)
            return self.generic_visit(node)
    adapter=Inventory();tree=ast.fix_missing_locations(adapter.visit(tree))
    need(adapter.sources==adapter.inputs==1,"Only the exact32-source/nine-input inventory expressions may differ")
    exec(compile(tree,__file__+"::local_inventory_adapter","exec"),namespace)
    return namespace["audit"],namespace["physical_tools"]


def adapted_stop_audit(gate):
    tree=ast.parse(inspect.getsource(gate.stop_math_evidence))
    old_policy=ast.parse('policy["coarse_retract_tilt_deg_s"] == 30.',mode="eval").body
    new_policy=ast.parse('28. <= policy["coarse_retract_tilt_deg_s"] <= 31.',mode="eval").body
    old_cap=ast.parse('maximum_negative_rate <= 30. + 1e-4',mode="eval").body
    new_cap=ast.parse('maximum_negative_rate <= policy["coarse_retract_tilt_deg_s"] + 1e-4',mode="eval").body
    class LocalCap(ast.NodeTransformer):
        policy=cap=actor=0
        def visit_Compare(self,node):
            key=ast.dump(node,include_attributes=False)
            if key==ast.dump(old_policy,include_attributes=False):
                self.policy+=1;return ast.copy_location(new_policy,node)
            if key==ast.dump(old_cap,include_attributes=False):
                self.cap+=1;return ast.copy_location(new_cap,node)
            return self.generic_visit(node)
        def visit_Constant(self,node):
            if node.value=="upstream_gate_controller_source_sha256":
                self.actor+=1;return ast.copy_location(ast.Constant("upstream_local_controller_source_sha256"),node)
            if node.value=="Only declared stop reserve varies with the fixed gentle retract and fine profile":
                return ast.copy_location(ast.Constant("Only declared local retract cap and stop reserve vary; all fine actions are fixed"),node)
            return node
    adapter=LocalCap();tree=ast.fix_missing_locations(adapter.visit(tree))
    need(adapter.policy==adapter.cap==adapter.actor==1,"Only reviewed local-cap and actor ownership predicates may differ")
    namespace=dict(gate.__dict__);namespace["CONTROLLER_SHA"]=CONTROLLER_SHA
    exec(compile(tree,__file__+"::declared_local_cap_adapter","exec"),namespace)
    return namespace["stop_math_evidence"]


def local_policy_metadata(row,direct):
    policy=row["declared_policy"];cap=policy["coarse_retract_tilt_deg_s"]
    need(type(cap) in (int,float) and math.isfinite(cap) and 28.<=cap<=31.
        and policy["coarse_retract_u_accel_cap"]==3.,"Local actuator cap/acceleration differs")
    for params in [row["result"]["policy_params"],*(detail["controller_status"]["policy_params"] for detail in direct)]:
        need(params["coarse_retract_tilt_deg_s"]==cap and params["coarse_retract_u_accel_cap"]==3.
            and params["coarse_stop_reserve_ml"]==policy["coarse_stop_reserve_ml"]
            and params["local_retract_speed_bounds_deg_s"]==[28.,31.]
            and params["reference_completed_gate_source_sha256"]=="8909808e0d5d211ee8abc8b9ed23e60b56c09a3911f7eb89f5a511b1c5fc7bad"
            and params["new_local_phase_not_a_resume_or_rewrite_of_old_results"] is True,
            "Actual local profile does not match the predeclared cap/reserve and frozen ancestor")
    for detail in direct:
        status=detail["controller_status"]
        need(status["coarse_retract_tilt_deg_s"]==cap and status["coarse_retract_u_accel_cap"]==3.
            and status["upstream_local_controller_source_sha256"]==CONTROLLER_SHA
            and status["upstream_local_condition_seed"]==row["seed"],"Per-frame local ownership/profile differs")


def validate_local_schedule(protocol,run,root):
    config=protocol["config"];cases=config["cases"]
    need(sha(root/PLAN_FILE)==PLAN_SHA and protocol["input_sha256"][PLAN_FILE]==PLAN_SHA
        and config["engineering_plan_raw_sha256"]==PLAN_SHA,"Local bounded plan must be the ninth frozen input")
    plan=read(root/PLAN_FILE)
    need(plan["draft"] is False and plan["maximum_local_profiles"]==4
        and plan["maximum_actual_local_engineering_cases"]==16 and plan["previous_actual_cases"]==5
        and plan["permitted_reserve_bounds_ml"]==[0.,12.] and plan["permitted_retract_cap_bounds_deg_s"]==[28.,31.]
        and plan["candidate_must_pass_all_four_seen_cases"] is True,"Separate local phase budget or bounds changed")
    need(type(config["local_profile_index"]) is int and 1<=config["local_profile_index"]<=4,
        "A preregistered local profile index1..4 is required")
    seeds=[case["seed"] for case in cases]
    need(seeds==[199308] or len(seeds)==3 and set(seeds)==set(KNOWN_SEEDS[1:]),
        "A local profile has one first check or its complete three remaining seen conditions")
    need(all(case["policy"]==cases[0]["policy"] and case["role"]=="candidate" for case in cases),
        "A profile run may not mix local policies or treatment roles")
    if len(cases)==3:
        path=(root/config["first_check_run"]).resolve()
        need(path.is_relative_to(root/"droplet_out/pour_policy_upstream40") and sha(path/"independent_audit.json")==config["first_check_audit_sha256"],
            "Original passing first-check audit changed or escaped its workspace")
        first=read(path/"independent_audit.json");first_protocol=read(path/"protocol.json")
        rows=[json.loads(line) for line in (path/"episodes.jsonl").read_text().splitlines()]
        need(first["complete"] is True and first["pass"] is True and first["auditor_source_sha256"]==sha(__file__)
            and len(rows)==1 and rows[0]["seed"]==199308 and rows[0]["refine_assessment"]["feasible"] is True
            and rows[0]["declared_policy"]==cases[0]["policy"]
            and first_protocol["source_sha256"]==protocol["source_sha256"]
            and first_protocol["config"]["local_profile_index"]==config["local_profile_index"]
            and utc(first["created_at_utc"])<utc(protocol["created_at_utc"]),
            "Three remaining cases require the same exact-source/profile audited primary-passing199308 first check")
        for filename,digest in first["input_artifact_sha256"].items():need(sha(path/filename)==digest,"Passing first-check evidence changed")
    return plan


def audit(run,root=ROOT):
    run,root=Path(run).resolve(),Path(root).resolve()
    gate=load_gate(root);numerical,physical_tools=adapted_physical_audit(gate)
    protocol=read(run/"protocol.json");local_plan=validate_local_schedule(protocol,run,root)
    result=numerical(run,root)
    stage,physical,unused=physical_tools(root,CONTROLLER)
    ref=physical.load_cpu_reference(root);geometry=ref.Geometry(run,root,protocol)
    stop_audit=adapted_stop_audit(gate)
    rows=[json.loads(line,parse_constant=ref.reject_constant) for line in (run/"episodes.jsonl").read_text().splitlines()]
    for row,report in zip(rows,result["episode_reports"]):
        records,error=ref.gz(run/"traces"/(row["episode_id"]+".steps.jsonl.gz"));need(error is None,"Truncated original local action")
        steps=[item for item in records if item["type"]=="step"]
        direct=[item for item in records if item["type"]=="direct_step_evidence"]
        local_policy_metadata(row,direct)
        report["explicit_coarse_stop_evidence"]=stop_audit(row,steps,direct,geometry)
        report["explicit_coarse_stop_evidence"]["declared_negative_retract_cap_deg_s"]=row["declared_policy"]["coarse_retract_tilt_deg_s"]
        report["pre_stop_reference_equivalence"]=report.pop("known_baseline_equivalence",None)
        if report["pre_stop_reference_equivalence"] is None:
            report["pre_stop_reference_equivalence"]=gate.compare_pre_stop_reference(run,row,
                {"raw_steps":steps,"raw_direct":direct},protocol,root,ref)
        if row["seed"]==199308:need(report["pre_stop_reference_equivalence"]["verified"],"The known first check must retain its completed pre-stop physics")
        report["local_profile_index"]=protocol["config"]["local_profile_index"]
    result.update(scope="independent_local_engineering_physical_identity_and_declared_stop_retract_audit_not_task_success",
        created_at_utc=datetime.now(timezone.utc).isoformat(),auditor_source_sha256=sha(__file__),
        immutable_gate_auditor_sha256=GATE_AUDITOR_SHA,engineering_plan_file=PLAN_FILE,
        engineering_plan_raw_sha256=PLAN_SHA,local_profile_index=protocol["config"]["local_profile_index"],
        source_inventory_adapter_only=32,input_inventory_adapter_only=9,
        all_cases_primary_passed=all(report["refine_assessment"]["feasible"] for report in result["episode_reports"]),
        previous_reserve_only_phase_remains_closed_and_failed=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();result=audit(args.run)
    with args.output.open("x",encoding="utf8") as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("episode_reports","source_sha256","input_sha256","gui_sha256","protected_file_sha256")},indent=2))
