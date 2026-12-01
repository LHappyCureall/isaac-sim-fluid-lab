"""Calibrate vision, learn when to regrasp, and calibrate a moving-belt intercept in Isaac Sim."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent


def save(path, value):
    with path.open("x",encoding="utf8") as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write("\n")


def read(path):
    return json.loads(path.read_text("utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Study:
    def __init__(self,cell,args):
        self.cell=cell
        self.root=args.out
        self.stage=args.stage
        self.path=args.out/args.stage
        self.path.mkdir(parents=True,exist_ok=False)
        self.sources={n:digest(HERE/n) for n in ("train.py","cell.py","vision.py")}
        save(self.path/"protocol.json",dict(stage=args.stage,started_utc=datetime.now(timezone.utc).isoformat(),
             sources=self.sources,settings=read(HERE/"plan.json")))
        self.rows=[]

    def trial(self, split, case, model, mode, **options):
        begin=time.monotonic()
        row=self.cell.evaluate(case,model,mode,**options)
        row.update(split=split,wall_s=round(time.monotonic()-begin,3))
        self.rows.append(row)
        with (self.path/"episodes.jsonl").open("a",encoding="utf8") as log:
            log.write(json.dumps(row,allow_nan=False)+"\n")
        print(split,case["seed"],mode,row["passed"],"cups",len(row["cups"]),flush=True)
        return row

    def localization(self,plan):
        from vision import fit
        from cell import conditions
        data={}
        for split in ("calibration","validation"):
            data[split]=[]
            for j,seed in enumerate(plan[split]):
                case=conditions(seed,(10,20,30)[j%3])
                self.cell.reset(case)
                _,detect=self.cell.capture()
                data[split].append(dict(seed=seed,detect=detect,label_xy=self.cell.truth()))
        save(self.path/"camera_samples.json",data)
        model,comparison=fit(data["calibration"],data["validation"])
        save(self.path/"camera_model.json",model)
        save(self.path/"validation.json",comparison)
        print("CAMERA",model,flush=True)
        if model["validation_worst_mm"] > 8.:
            raise ValueError("Camera validation exceeded 8 mm; stop before physical orders")
        for j,seed in enumerate(plan["test"]):
            case=conditions(seed,(10,20,30)[j%3])
            for mode in (("fixed","visual") if j%2==0 else ("visual","fixed")):
                self.trial("test",case,model,mode)

    def recovery(self,plan):
        from cell import conditions
        model=read(self.root/"localization/camera_model.json")
        if not (self.root/"localization/complete.json").exists():
            raise RuntimeError("Complete localization study first")
        for j,seed in enumerate(plan["development"]):
            bias=plan["bias_mm"][j%len(plan["bias_mm"])]
            self.trial("development",conditions(seed,20),model,"visual",bias=[0.,bias/1000])
        pairs=[(a["probe_n"],a["actual_lift_mm"]>=12) for row in self.rows
               for c in row["cups"].values() for a in c["attempts"]]
        if not pairs or len({valid for _,valid in pairs})!=2:
            raise RuntimeError("Both missed and successful probe lifts are needed to fit a retry rule")
        def cost(thresh):
            return sum((2 if not ok else 1) for force,ok in pairs if (force>=thresh)!=ok)
        threshold=min(plan["threshold_candidates_n"],key=lambda t:(cost(t),t))
        save(self.path/"retry_model.json",dict(threshold_n=threshold,development_grasps=len(pairs),
            missed_lifts=sum(not ok for _,ok in pairs),candidate_errors={str(t):cost(t) for t in plan["threshold_candidates_n"]},
            camera_sha256=digest(self.root/"localization/camera_model.json")))
        for j,seed in enumerate(plan["test"]):
            case=conditions(seed,20)
            bias=[0.,plan["test_bias_mm"][j%len(plan["test_bias_mm"])]/1000]
            for mode in (("visual","retry") if j%2==0 else ("retry","visual")):
                self.trial("test",case,model,mode,threshold=threshold if mode=="retry" else None,bias=bias)

    def conveyor(self,plan):
        from cell import conditions
        model=read(self.root/"localization/camera_model.json")
        if not (self.root/"recovery/complete.json").exists():
            raise RuntimeError("Complete retry study first")
        for seed in plan["indexed_development"]:
            self.trial("development",conditions(seed,8,True),model,"indexed")
        for seed in plan["indexed_test"]:
            self.trial("test",conditions(seed,8,True),model,"indexed")
        for lead in plan["lead_candidates"]:
            for seed in plan["moving_development"]:
                row=self.trial("development",conditions(seed,8,True),model,"moving",lead=lead)
                row["lead"]=lead
        def score(lead):
            group=[r for r in self.rows if r.get("lead")==lead]
            errors=[math_dist(a["at_close_xy"],a["command_xy"]) for r in group
                    for c in r["cups"].values() for a in c["attempts"]]
            return (-sum(r["passed"] for r in group),sum(errors)/len(errors) if errors else 10.)
        best=min(plan["lead_candidates"],key=score)
        save(self.path/"belt_model.json",dict(lead_fraction=best,lead_candidates=plan["lead_candidates"],
             objective_by_candidate={str(k):list(score(k)) for k in plan["lead_candidates"]},
             belt_speed_m_s=.006,camera_sha256=digest(self.root/"localization/camera_model.json")))
        for seed in plan["moving_test"]:
            self.trial("test",conditions(seed,8,True),model,"moving",lead=best)

    def finish(self):
        groups={}
        for row in self.rows:
            k=row["split"]+"_"+row["mode"]
            g=groups.setdefault(k,dict(orders=0,passes=0,knockover_orders=0,cups_attempted=0,
                        first_probe_lifted=0,retried=0,rescued=0,missing_orders=0))
            g["orders"]+=1
            g["passes"]+=int(row["passed"])
            g["knockover_orders"]+=int(bool(row.get("knocked")))
            g["missing_orders"]+=int(len(row["cups"])<len(row.get("sequence","?")))
            for c in row["cups"].values():
                g["cups_attempted"]+=1
                g["first_probe_lifted"]+=int(c["first_probe_lift_ok"])
                g["retried"]+=int(len(c["attempts"])>1)
                g["rescued"]+=int(len(c["attempts"])>1 and not c["first_probe_lift_ok"] and c["final_ok"] and c["carry_ok"] and c["stable"])
        save(self.path/"complete.json",dict(stage=self.stage,groups=groups,
             finished_utc=datetime.now(timezone.utc).isoformat(),episodes_sha256=digest(self.path/"episodes.jsonl")))
        print("STAGE_COMPLETE",self.stage,groups,flush=True)


def math_dist(a,b):
    return float(np.linalg.norm(np.asarray(a)-b))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["localization","recovery","conveyor","demo"],default="demo")
    p.add_argument("--variant",choices=["visual","retry","indexed","moving"],default="visual")
    p.add_argument("--seed",type=int,default=69201)
    p.add_argument("--headless",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--models",type=Path,default=HERE/"models")
    args=p.parse_args()
    sdk=Path(os.environ["ISAAC_PATH"])
    root=HERE.parents[2] if (HERE.parents[2]/"projects/franka_cup_orders").is_dir() else sdk
    for n in ("franka_cup_orders","franka_cup_cell","franka_air_hockey"):
        sys.path.insert(0,str(root/"projects"/n))
    # This project's vision.py and cell.py own the staged study.
    sys.path.insert(0,str(HERE))
    jaw=read(root/"projects/franka_cup_cell/policy.json")["jaw_mm"]
    args.out=args.out or sdk/"training_lab/runs/cup_handling"/("demo_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f") if args.stage=="demo" else "study_001")
    if args.stage=="demo":
        args.out.mkdir(exist_ok=False,parents=True)
    elif (args.out/args.stage).exists():
        p.error("Stage output already exists; use a new output root for a new study")
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":args.headless,"width":960,"height":640,"renderer":"RayTracedLighting",
        "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false","--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    code=0
    try:
        from cell import Cell,conditions
        belt=args.stage=="conveyor" or (args.stage=="demo" and args.variant in ("indexed","moving"))
        cell=Cell(app,args.headless,jaw,belt)
        if args.stage=="demo":
            policy=read(args.models/"camera_model.json")
            threshold=read(args.models/"retry_model.json")["threshold_n"] if args.variant=="retry" else None
            lead=read(args.models/"belt_model.json")["lead_fraction"] if args.variant=="moving" else 1.
            row=cell.evaluate(conditions(args.seed,8 if belt else 30,belt),policy,args.variant,threshold=threshold,lead=lead)
            save(args.out/"result.json",row)
            print("DEMO",row["passed"],flush=True)
            if not args.headless:
                while app.is_running():
                    app.update()
            code=0 if row["passed"] else 2
        else:
            study=Study(cell,args)
            getattr(study,args.stage)(read(HERE/"plan.json")[args.stage])
            study.finish()
    except Exception:
        import traceback
        traceback.print_exc()
        code=1
    finally:
        app.close(exit_code=code)


if __name__=="__main__":
    main()
