"""CPU-only counterexamples for explicit stop and completed-prefix evidence."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("new_gate_auditor",HERE/"audit_gate_pilot.py")
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def observation(received=15.,inflight=5.,flow=10.):
    return {"target_ml":40.,"received_ml":received,"inflight_ml":inflight,"flow_ml_s":flow}


def action(obs,reserve):
    predicted=obs["received_ml"]+obs["inflight_ml"]+max(0.,obs["flow_ml_s"])*.26
    return {"stop":predicted+10.+reserve>=40.,"predicted_final_ml":predicted,
        "remaining_committed_ml":40.-obs["received_ml"]-obs["inflight_ml"],
        "requested_tilt_deg_s":24.8,"prediction_basis":"received_plus_ballistic_catchable_inflight_plus_flow_tail"}


class ExplicitStopTests(unittest.TestCase):
    def test_reserve_is_explicit_stop_not_measurement_target(self):
        obs=observation()
        self.assertFalse(action(obs,6.)["stop"])
        self.assertTrue(action(obs,8.)["stop"])
        audit.assert_stop_action(obs,action(obs,8.),8.)
        self.assertEqual(obs["target_ml"],40.)

    def test_closed_inclusive_threshold_and_reserve_bounds(self):
        obs=observation(24.,0.,0.)
        audit.assert_stop_action(obs,action(obs,6.),6.)
        self.assertTrue(action(obs,6.)["stop"])
        for reserve in (-1.,12.1,float("nan"),True):
            with self.assertRaises(ValueError):audit.assert_stop_action(obs,action(obs,6.),reserve)

    def test_target_relabelling_rejected(self):
        obs=observation();out=action(obs,6.);obs["target_ml"]=34.
        with self.assertRaises(ValueError):audit.assert_stop_action(obs,out,6.)

    def test_prediction_bias_and_actual_stop_cannot_be_changed(self):
        obs=observation()
        for key,value in (("predicted_final_ml",30.),("stop",True),("remaining_committed_ml",99.),
            ("requested_tilt_deg_s",25.6),("prediction_basis","new_model")):
            out=action(obs,6.);out[key]=value
            with self.assertRaises(ValueError):audit.assert_stop_action(obs,out,6.)

    def test_negative_flow_keeps_original_zero_floor(self):
        obs=observation(flow=-10.)
        self.assertEqual(audit.assert_stop_action(obs,action(obs,6.),6.),20.)

    def test_actual_parent_numerical_adapter_loads_without_gpu(self):
        base=audit.load_base()
        adapted,physical=audit.adapted_base(base)
        self.assertEqual(adapted.__globals__["COLLECTOR"],audit.COLLECTOR)
        self.assertEqual(adapted.__globals__["CONTROLLERS"],{audit.CONTROLLER:audit.CONTROLLER_SHA})
        self.assertIs(adapted.__globals__["physical_tools"],physical)
        self.assertEqual(audit.sha(audit.ROOT/audit.BASE_FILE),audit.BASE_SHA)

    def prefix_fixture(self,directory):
        root=Path(directory);old_run=root/"prior";completed=old_run/"completed";completed.mkdir(parents=True)
        trace=old_run/"traces"/"old.steps.jsonl.gz";trace.parent.mkdir();trace.write_bytes(b"bound test raw")
        old={"seed":199308,"episode_id":"old"};oldpath=completed/"old.json";oldpath.write_text(json.dumps(old))
        step={"type":"step","step":0,"physical_time_s":0.,"physics_dt_s":1/60,"source_time":0.,
            "truth":{"mass_kg":1.},"solver_substeps":4,"observation":{"phase":"coarse_fast_retract"}}
        direct={"type":"direct_step_evidence","step":0,"physical_time_s":0.,
            "kinematics":{"dense_240_hz_samples":[]},"partitions":{"total":11625},"maximum_all_label_spilled_particles":0}
        records=[copy.deepcopy(step),copy.deepcopy(direct)]
        class Reference:
            @staticmethod
            def inside(base,name):return Path(base)/name
            @staticmethod
            def gz(path):return records,None
        plan={"config":{"known_reference_sha256":{oldpath.relative_to(root).as_posix():audit.sha(oldpath),
            trace.relative_to(root).as_posix():audit.sha(trace),"other1":"x","other2":"y"}}}
        # The real artifact guard is retained; supply two real unrelated bindings.
        for name in ("other1","other2"):
            path=root/name;path.write_text(name);plan["config"]["known_reference_sha256"][name]=audit.sha(path)
        report={"raw_steps":[step],"raw_direct":[direct]}
        return root,plan,report,Reference

    def test_t0_counter_exception_does_not_hide_actual_state(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root,plan,report,ref=self.prefix_fixture(directory)
            proof=audit.compare_pre_stop_reference(root,{"seed":199308},report,plan,root,ref)
            self.assertTrue(proof["verified"])
            report["raw_steps"][0]["truth"]["mass_kg"]=2.
            with self.assertRaises(ValueError):audit.compare_pre_stop_reference(root,{"seed":199308},report,plan,root,ref)

    def test_future_command_sample_cannot_enter_pre_stop_proof(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root,plan,report,ref=self.prefix_fixture(directory)
            # Matching both logs is insufficient if the sample is after the endpoint.
            records=ref.gz(None)[0]
            sample={"time_s":1/240}
            records[1]["kinematics"]["dense_240_hz_samples"]=[sample]
            report["raw_direct"][0]["kinematics"]["dense_240_hz_samples"]=[sample]
            with self.assertRaises(ValueError):audit.compare_pre_stop_reference(root,{"seed":199308},report,plan,root,ref)


if __name__=="__main__":unittest.main()
