"""CPU counterexamples for combined engineering/formal integrity and selection."""

import copy
import importlib.util
from pathlib import Path
import unittest


HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("new_combined_upstream_audit",HERE/"audit_upstream_experiment.py")
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def synthetic_row(dose,seed=199308,feasible=True):
    strict={"valid_evidence":True,"dose_passed":39.96<=dose<=40.04,"full_home_within_deadline":True,
        "maximum_all_label_spilled_particles":0,"spill_passed":True,"no_late_dose_change":True,
        "tolerance_ml":.04,"feasible":39.96<=dose<=40.04}
    def assessment(tolerance):
        passed=40.-tolerance<=dose<=40.+tolerance
        return {**strict,"dose_passed":passed,"tolerance_ml":tolerance,"feasible":passed}
    return {"seed":seed,"target_ml":40.,"declared_policy":{"coarse_stop_reserve_ml":8.,"coarse_retract_tilt_deg_s":29.},
        "result":{"target_ml":40.,"received_ml":dose,"physical_time_s":5.},
        "strict_assessment":strict,"refine_assessment":assessment(.5),"easy_assessment":assessment(1.)}


class CombinedAuditTests(unittest.TestCase):
    def group(self,seeds=audit.KNOWN):
        return {"protocol":{"config":{"local_profile_index":1}},"rows":[synthetic_row(40.,seed) for seed in seeds]}

    def test_all_four_seen_are_required_never_one_lucky_case(self):
        self.assertIsNotNone(audit.first_joint_profile([self.group()]))
        self.assertIsNone(audit.first_joint_profile([self.group((199308,))]))
        broken=self.group();broken["rows"][2]["refine_assessment"]["feasible"]=False
        self.assertIsNone(audit.first_joint_profile([broken]))

    def test_duplicate_or_missing_condition_cannot_complete_gate(self):
        for seeds in ((199308,197304,197304,198403),(199308,197304,198304)):
            with self.assertRaises(ValueError):audit.first_joint_profile([self.group(seeds)])

    def test_failed_first_check_cannot_authorize_remaining_three(self):
        group=self.group();group["rows"][0]["refine_assessment"]["feasible"]=False
        with self.assertRaises(ValueError):audit.first_joint_profile([group])

    def test_first_success_is_not_replaced_with_later_faster_profile(self):
        first=self.group();second=self.group();second["protocol"]["config"]["local_profile_index"]=2
        for row in second["rows"]:row["declared_policy"]["coarse_stop_reserve_ml"]=7.;row["result"]["physical_time_s"]=4.
        with self.assertRaises(ValueError):audit.first_joint_profile([first,second])

    def test_closed_boundaries_and_actual_grain_overage_are_retained(self):
        for dose in (39.5,40.5,40.507614):
            row=synthetic_row(dose);report={key:copy.deepcopy(row[key]) for key in ("strict_assessment","refine_assessment","easy_assessment")}
            audit.actual_closed_assessments(row,report)
        row=synthetic_row(40.507614);row["refine_assessment"]["dose_passed"]=True;row["refine_assessment"]["feasible"]=True
        report={key:copy.deepcopy(row[key]) for key in ("strict_assessment","refine_assessment","easy_assessment")}
        with self.assertRaises(ValueError):audit.actual_closed_assessments(row,report)

    def test_peak2_is_failed_even_when_dose_is_exact(self):
        row=synthetic_row(40.)
        for key in ("strict_assessment","refine_assessment","easy_assessment"):
            row[key].update(maximum_all_label_spilled_particles=2,spill_passed=True)
        report={key:copy.deepcopy(row[key]) for key in ("strict_assessment","refine_assessment","easy_assessment")}
        with self.assertRaises(ValueError):audit.actual_closed_assessments(row,report)

    def test_nan_result_cannot_rank_or_become_success(self):
        row=synthetic_row(float("nan"));report={key:copy.deepcopy(row[key]) for key in ("strict_assessment","refine_assessment","easy_assessment")}
        with self.assertRaises(ValueError):audit.actual_closed_assessments(row,report)

    def test_actual_completed_local_ledger_and_frozen_selection(self):
        root=audit.ROOT;plan=audit.read(root/"projects/pour_policy_upstream40/experiment_plan_002.json")
        local=[audit.inspect_original_run(name,"engineering_local",audit.LOCAL_FILE,audit.LOCAL_SHA,(32,9,3,66),root)
            for name in plan["local_engineering_runs"]]
        selected=audit.first_joint_profile(local)
        self.assertEqual(selected["policy"]["coarse_retract_tilt_deg_s"],29.)
        self.assertEqual(selected["policy"]["coarse_stop_reserve_ml"],8.)
        experiment=root/"droplet_out/pour_policy_upstream40/upstream40_001"
        selection=audit.read(experiment/"engineering_selection.json")
        audit.verify_selection(experiment,plan,local,selected,selection,root)
        changed=copy.deepcopy(selection);changed["source_sha256"]=selected.get("sources",{})
        with self.assertRaises(ValueError):audit.verify_selection(experiment,plan,local,selected,changed,root)

    def test_actual_completed_validation_uniform_record_schema(self):
        relative="droplet_out/pour_policy_upstream40/upstream40_001/validation"
        bundle=audit.inspect_original_run(relative,"validation",audit.STAGE_FILE,audit.STAGE_SHA,(31,10,3,66))
        self.assertEqual(len(bundle["rows"]),4)
        self.assertTrue(bundle["audit"]["validation_gate_passed"])
        self.assertEqual(bundle["record"]["audit_file"],"audit.json")
        self.assertEqual(set(bundle["record"]["input_artifact_sha256"]),set(audit.TOP5)|{"matrix.json","responses.jsonl"})


if __name__=="__main__":unittest.main()
