"""Reproduce the recorded order with read-only per-step instrumentation."""
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SDK = Path(os.environ["ISAAC_PATH"])
for project_name in ("franka_air_hockey","franka_cup_cell","franka_cup_orders"):
    sys.path.append(str(PROJECT/"projects"/project_name))

from adaptive_regrasp import save,read,digest
from random_orders import fixture
from vision import predict


def main():
    history = SDK/"training_lab/runs/cup_handling/random_orders/exam_975000000000"
    out = SDK/"training_lab/runs/cup_handling/edge_recovery/diagnosis_001"
    out.mkdir(parents=True,exist_ok=False)
    archive = read(history/"reviewed.json")
    assert digest(history/"exam.jsonl")==archive["journal_sha"]
    original = next(row for row in map(json.loads,(history/"exam.jsonl").read_text().splitlines())
                    if row["seed"]==975000000004)
    base = HERE/"models/regrasp_candidate_20261202.json"
    assert digest(base)==archive["champion_sha"]
    assert original["case"]==json.loads(json.dumps(fixture(975000000004,3)))
    from isaacsim import SimulationApp
    app = SimulationApp({"headless":True,"renderer":"RayTracedLighting","extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    code = 1
    try:
        from random_cup_cell import RandomCupCell
        from panda_ik import fk
        from PIL import Image
        class Instrumented(RandomCupCell):
            def grasp(self,n,pick):
                self.operation = ("retry_" if self.rescan_name==n else "first_")+n
                return super().grasp(n,pick)

            def deliver_to_slot(self,n):
                self.operation="deliver_"+n
                return super().deliver_to_slot(n)

            def release_and_rescan(self,point,model,n):
                self.operation="backoff_"+n
                return super().release_and_rescan(point,model,n)

            def move(self,seconds,end=None,grip=None,watch=None):
                self.motion = {1.15:"approach",.36:"correct",1.:"descend",.45:"close",.40:"lift_or_release",
                               .15:"trial_hold",.55:"lift_high",1.75:"carry",.80:"withdraw",
                               .60:"settle"}.get(seconds,str(seconds))
                return super().move(seconds,end,grip,watch)

            def capture(self):
                rgb,found=super().capture()
                i=len(self.readings)
                Image.fromarray(rgb).save(out/f"rgb_{i}.png")
                self.readings.append(dict(frame=self.frame,operation=self.operation,
                    estimated={n:x.tolist() for n,x in predict(found,self.camera_model).items()},
                    measured={n:self.sample(n)["xyz"][:2] for n in self.case["sequence"]}))
                return rgb,found

        cell=Instrumented(app,True,read(PROJECT/"projects/franka_cup_cell/policy.json")["jaw_mm"])
        cell.case=original["case"]
        cell.readings=[]
        cell.operation="reset"
        cell.motion="reset"
        steps=[]
        step=cell.world.step
        def observed_step(*args,**kwargs):
            result=step(*args,**kwargs)
            b=cell.sample("B")
            hand=fk(cell.arm.get_dof_positions()[0,cell.dofs])[0]["panda_hand"]
            tcp=hand[:3,3]+.100*hand[:3,2]
            steps.append(dict(frame=cell.frame+1,op=cell.operation,motion=cell.motion,tcp=tcp.tolist(),**b))
            return result
        cell.world.step=observed_step
        row=cell.order(original["case"],read(HERE/"models/camera_model.json"),
                       read(HERE/"models/retry_model.json")["threshold_n"],read(base))
        import gzip
        with gzip.open(out/"trace.jsonl.gz","wt",encoding="utf8") as f:
            for s in steps: f.write(json.dumps(s,allow_nan=False)+"\n")
        first=next((s for s in steps if s["tilt"]>30),None)
        save(out/"diagnosis.json",dict(source_sha=digest(base),original=original,result=row,
             camera=cell.readings,first_tilt=first,trace_sha=digest(out/"trace.jsonl.gz")))
        print("REPRO",row["passed"],row["knocked"],"first tilt",first,"camera",cell.readings,flush=True)
        code=0
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        app.close(exit_code=code)

if __name__=="__main__":
    main()
