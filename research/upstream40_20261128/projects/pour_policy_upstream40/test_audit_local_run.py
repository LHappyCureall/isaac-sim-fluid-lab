"""CPU-only formal closure, actual-anchor, retry and pre-intervention guards."""

import copy
import importlib.util
import json
from pathlib import Path
import unittest


HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("new_local_stage",HERE/"audit_local_run.py")
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def profiles():
    fixed={"enable_retry":True,"first_approach_tilt_deg":87.1,"retry_approach_tilt_deg":87.2,"coarse_dose_tilt_deg_s":24.8}
    return {"baseline":{**fixed,"coarse_retract_tilt_deg_s":None,"coarse_retract_u_accel_cap":6.,"coarse_stop_reserve_ml":0.},
        "candidate":{**fixed,"coarse_retract_tilt_deg_s":29.,"coarse_retract_u_accel_cap":3.,"coarse_stop_reserve_ml":8.}}


class StageTests(unittest.TestCase):
    def test_profile_exact_legacy_and_bounded_candidate(self):
        audit.validate_profiles(profiles())
        for role,key,value in (("baseline","coarse_retract_tilt_deg_s",30.),("baseline","coarse_stop_reserve_ml",1.),
            ("candidate","coarse_retract_tilt_deg_s",27.9),("candidate","first_approach_tilt_deg",87.)):
            changed=profiles();changed[role][key]=value
            with self.assertRaises(ValueError):audit.validate_profiles(changed)

    def matrix(self):
        p=profiles()
        return {"draft":False,"stage":"validation","profiles":p,"cases":[{"case_id":f"validation_{role}_s{seed}",
            "target_ml":40.,"seed":seed,"role":role,"candidate_id":role,"profile_key":role,
            "split":"development","policy":p[role]} for role in ("baseline","candidate") for seed in audit.VALIDATION]}

    def test_schedule_never_uses_seen_seeds_or_drops_hard_case(self):
        matrix=self.matrix();audit.validate_matrix(matrix,"validation")
        matrix["cases"][0]["seed"]=199308
        with self.assertRaises(ValueError):audit.validate_matrix(matrix,"validation")
        matrix=self.matrix();matrix["cases"].pop()
        with self.assertRaises(ValueError):audit.validate_matrix(matrix,"validation")

    def test_actual_completed_local_anchor_retry_binding(self):
        local=audit.load_local();gate,parent,physical,episode,retry=audit.physical_tools(local,audit.ROOT)
        run=audit.ROOT/"droplet_out/pour_policy_upstream40/local29r8_001"
        row=json.loads((run/"episodes.jsonl").read_text());plan=audit.read(run/"protocol.json")
        ref=physical.load_cpu_reference(audit.ROOT);geometry=ref.Geometry(run,audit.ROOT,plan)
        records,error=ref.gz(run/"traces"/(row["episode_id"]+".steps.jsonl.gz"));self.assertIsNone(error)
        self.assertEqual(records,audit.original_action_records(run,row,ref))
        missing=copy.deepcopy(row);missing["artifacts"].pop("traces/"+row["episode_id"]+".steps.jsonl.gz")
        with self.assertRaises(ValueError):audit.original_action_records(run,missing,ref)
        report={"raw_steps":[r for r in records if r["type"]=="step"],
            "raw_direct":[r for r in records if r["type"]=="direct_step_evidence"]}
        view={**plan,"profile_raw_sha256":plan["config_raw_sha256"]}
        result=retry(row,report,view,physical.parent,geometry,{"profile_id":plan["config"]["profile_id"]})
        self.assertEqual(result["actual_cycles_started"],0)
        self.assertAlmostEqual(result["first_coarse_anchor"]["received_ml"],39.621879,places=10)
        status=copy.deepcopy(report["raw_direct"][-1]["controller_status"])
        status["control_target_ml"]=32.
        with self.assertRaises(ValueError):audit.validate_retry_status(status,row["declared_policy"],audit.CONTROLLER_SHA,40.,
            plan["config"]["profile_id"],plan["config_raw_sha256"],row["seed"])

    def prefix(self):
        step={"step":0,"physical_time_s":0.,"physics_dt_s":1/60,"source_time":0.,"truth":{"received_ml":0.},
            "solver_substeps":4,"observation":{"phase":"coarse_fast_retract"}}
        direct={"step":0,"physical_time_s":0.,"kinematics":{"dense_240_hz_samples":[]},"partitions":{"total":11625},
            "maximum_all_label_spilled_particles":0}
        return {"raw_steps":[step],"raw_direct":[direct]}

    def test_pair_before_earlier_stop_does_not_require_later_anchor_equal(self):
        a,b=self.prefix(),self.prefix();a["raw_steps"][0]["solver_substeps"]=6
        proof=audit.paired_prefix(a,b);self.assertTrue(proof["verified"])
        self.assertEqual(proof["through_physical_time_s"],0.)
        b["raw_steps"][0]["truth"]["received_ml"]=1.
        with self.assertRaises(ValueError):audit.paired_prefix(a,b)

    def test_future_dense_command_rejected_even_when_both_equal(self):
        a,b=self.prefix(),self.prefix()
        for report in (a,b):report["raw_direct"][0]["kinematics"]["dense_240_hz_samples"]=[{"time_s":1/240}]
        with self.assertRaises(ValueError):audit.paired_prefix(a,b)


if __name__=="__main__":unittest.main()
