"""CPU reporting guards; synthetic records are never physical-result evidence."""
import copy,hashlib,importlib.util,tempfile,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("upstream_compact_guards",HERE/"curate_upstream_results.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def row():
    result={"received_ml":40.,"error_ml":0.,"physical_time_s":5.,"wall_seconds":20.,"mass_conserved":True,"all_states_finite":True,"measurement_basis":"synthetic_cpu_contract_only","measurement_physical_time_s":5.,"termination_reason":"fixture"}
    return {"episode_id":"fixture","role":"candidate","stage":"test","seed":1,"target_ml":40.,"declared_policy":{},"result":result,"response_events":[],"refine_assessment":{"maximum_all_label_spilled_particles":0,"valid_evidence":True,"full_home_within_deadline":True,"no_late_dose_change":True,"feasible":True},"easy_assessment":{"feasible":True},"strict_assessment":{"feasible":True},"wall_seconds":25.,"post_observation":None,"protocol_id":"fixture","physics_fingerprint":"fixture","artifacts":{"traces/fixture.steps.jsonl.gz":"0"*64}}

class Guards(unittest.TestCase):
    def compact(self,r):
        with tempfile.TemporaryDirectory(dir=HERE,prefix="_cpu_curator_") as name:
            run=Path(name).resolve();self.assertTrue(run.is_relative_to(HERE))
            (run/"completed").mkdir();(run/"completed/fixture.json").write_text("synthetic_cpu_contract_only")
            return m.compact(r,"test",run)
    def test_missing_post_remains_null_without_claiming_two_seconds(self):
        r=row();r["refine_assessment"]["valid_evidence"]=False;r["refine_assessment"]["feasible"]=False
        c=self.compact(r);self.assertIsNone(c["post_physical_seconds"]);self.assertIsNone(c["original_post_sha256"]);self.assertFalse(c["refine_feasible"])
    def test_private_error_text_is_hashed_not_published(self):
        r=row();private="private-drive/users/example/failed.log";r["post_observation"]={"error":private}
        c=self.compact(r);self.assertEqual(c["post_observation_error_sha256"],hashlib.sha256(private.encode()).hexdigest());self.assertNotIn(private,str(c))
    def test_primary_band_is_closed_and_does_not_round_overage(self):
        rs=[]
        for received in [39.5,40.5,40.507614]:
            r=row();r["result"]["received_ml"]=received;r["result"]["error_ml"]=received-40.;rs.append(self.compact(r))
        self.assertEqual(m.metrics(rs)["cases"],3);self.assertEqual(m.metrics(rs)["dose_passes"],2)
    def test_overall_missing_audit_cannot_make_a_report(self):
        with tempfile.TemporaryDirectory(dir=HERE,prefix="_cpu_curator_") as name:
            self.assertTrue(Path(name).resolve().is_relative_to(HERE))
            with self.assertRaises(FileNotFoundError):m.build_summary(Path(name))
if __name__=="__main__":unittest.main()
