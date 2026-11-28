"""CPU guards for the new bounded local actor and independently measured cap."""

import copy
import gzip
import importlib.util
import json
from pathlib import Path
import unittest


HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("new_local_evidence",HERE/"audit_local_pilot.py")
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


class LocalAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate=audit.load_gate()
        cls.physical,cls.tools=audit.adapted_physical_audit(cls.gate)
        cls.stop=staticmethod(audit.adapted_stop_audit(cls.gate))
        run=audit.ROOT/"droplet_out/pour_policy_upstream40/gate8_001"
        cls.row=json.loads((run/"episodes.jsonl").read_text())
        with gzip.open(run/"traces"/(cls.row["episode_id"]+".steps.jsonl.gz"),"rt") as stream:records=[json.loads(line) for line in stream]
        cls.steps=[item for item in records if item["type"]=="step"]
        cls.direct=[item for item in records if item["type"]=="direct_step_evidence"]
        unused,physical,unused=cls.tools(audit.ROOT,audit.CONTROLLER)
        ref=physical.load_cpu_reference(audit.ROOT)
        cls.geometry=ref.Geometry(run,audit.ROOT,json.loads((run/"protocol.json").read_text()))

    def synthetic_local_metadata(self,cap):
        row,direct=copy.deepcopy(self.row),copy.deepcopy(self.direct)
        row["declared_policy"]["coarse_retract_tilt_deg_s"]=cap
        params=[row["result"]["policy_params"]]
        for detail in direct:
            status=detail["controller_status"]
            status["upstream_local_controller_source_sha256"]=audit.CONTROLLER_SHA
            status["upstream_local_condition_seed"]=row["seed"]
            status["coarse_retract_tilt_deg_s"]=cap
            params.append(status["policy_params"])
        for item in params:
            item.update(coarse_retract_tilt_deg_s=cap,local_retract_speed_bounds_deg_s=[28.,31.],
                reference_completed_gate_source_sha256="8909808e0d5d211ee8abc8b9ed23e60b56c09a3911f7eb89f5a511b1c5fc7bad",
                new_local_phase_not_a_resume_or_rewrite_of_old_results=True)
        return row,direct

    def test_actual_physical_adapter_changes_only_ownership_inventory(self):
        self.assertEqual(self.physical.__globals__["COLLECTOR"],audit.COLLECTOR)
        self.assertEqual(self.physical.__globals__["KIND"],audit.KIND)
        self.assertEqual(self.physical.__globals__["CONTROLLERS"],{audit.CONTROLLER:audit.CONTROLLER_SHA})
        self.assertEqual(audit.sha(audit.ROOT/audit.GATE_AUDITOR),audit.GATE_AUDITOR_SHA)

    def test_completed30deg_trajectory_passes_looser31_declared_cap(self):
        # Actual old30deg trajectory is used only as a synthetic CPU annotation fixture.
        row,direct=self.synthetic_local_metadata(31.)
        audit.local_policy_metadata(row,direct)
        result=self.stop(row,self.steps,direct,self.geometry)
        self.assertGreater(result["maximum_completed_negative_retract_tilt_rate_deg_s"],29.)
        self.assertLess(result["maximum_completed_negative_retract_tilt_rate_deg_s"],31.)

    def test_same_actual30deg_trajectory_cannot_claim29_cap(self):
        row,direct=self.synthetic_local_metadata(29.)
        with self.assertRaises(ValueError):self.stop(row,self.steps,direct,self.geometry)

    def test_per_frame_cap_cannot_differ_from_declared_profile(self):
        row,direct=self.synthetic_local_metadata(29.)
        direct[3]["controller_status"]["policy_params"]["coarse_retract_tilt_deg_s"]=30.
        with self.assertRaises(ValueError):audit.local_policy_metadata(row,direct)

    def test_nonfinite_or_out_of_local_bounds_rejected(self):
        for cap in (27.9,31.1,float("nan"),True):
            row,direct=self.synthetic_local_metadata(cap)
            with self.assertRaises(ValueError):audit.local_policy_metadata(row,direct)

    def test_ownership_cannot_use_old_actor_sha(self):
        row,direct=self.synthetic_local_metadata(29.)
        direct[0]["controller_status"]["upstream_local_controller_source_sha256"]="old_actor"
        with self.assertRaises(ValueError):audit.local_policy_metadata(row,direct)

    def test_actual_new_first_check_schedule_has_ninth_frozen_plan(self):
        run=audit.ROOT/"droplet_out/pour_policy_upstream40/local29r8_001"
        protocol=audit.read(run/"protocol.json")
        audit.validate_local_schedule(protocol,run,audit.ROOT)
        changed=copy.deepcopy(protocol);changed["input_sha256"][audit.PLAN_FILE]="wrong"
        with self.assertRaises(ValueError):audit.validate_local_schedule(changed,run,audit.ROOT)

    def test_remaining_cases_cannot_be_unpaired_or_skip_known_first_check(self):
        run=audit.ROOT/"droplet_out/pour_policy_upstream40/local29r8_001"
        protocol=audit.read(run/"protocol.json")
        changed=copy.deepcopy(protocol)
        changed["config"]["cases"]=[copy.deepcopy(changed["config"]["cases"][0]) for unused in range(3)]
        for case,seed in zip(changed["config"]["cases"],(197304,197304,198403)):case["seed"]=seed
        with self.assertRaises(ValueError):audit.validate_local_schedule(changed,run,audit.ROOT)


if __name__=="__main__":unittest.main()
