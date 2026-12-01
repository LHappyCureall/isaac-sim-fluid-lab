"""Explicit publication list and independent aggregate checks for the three-cup cell."""
import hashlib
import json

FOLDER="projects/franka_cup_orders/"
SOURCES=("order_scene.py","run_order.py","fit_meter.py","review_orders.py","study.json","order_policy.json","README.md")
RESULT="results/franka_cup_orders_20261201.json"

def prepare(workspace):
    items=[(FOLDER+n,FOLDER+n) for n in SOURCES]
    items += [("play_franka_cup_orders.bat","play_franka_cup_orders.bat"),
              ("droplet_out/franka_cup_orders/test_002/pick_camera.png",FOLDER+"camera.png"),
              ("droplet_out/franka_cup_orders/reviewed.json",RESULT)]
    files=[]
    for src,dest in items:
        data=(workspace/src).read_bytes()
        if dest.endswith((".py",".bat")) or dest==FOLDER+"study.json":
            data=data.rstrip(b"\r\n")+b"\n"
        files.append((dest,data))
    return files

def check(root):
    model=json.loads((root/FOLDER/"order_policy.json").read_text("utf8"))
    report=json.loads((root/RESULT).read_text("utf8"))
    study=json.loads((root/FOLDER/"study.json").read_text("utf8"))
    assert model["kind"]=="three_cup_metering_v1" and set(model["lead_ml"])==set("ABC")
    for name,digest in model["simulation_source_sha256"].items():
        data=(root/FOLDER/name).read_bytes()
        assert digest in {hashlib.sha256(data).hexdigest(),hashlib.sha256(data+b"\n").hexdigest()}
    assert (root/FOLDER/"camera.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert set(model["training_seeds"])=={r["seed"] for r in study["calibration"]}
    text=(root/FOLDER/"order_policy.json").read_text("utf8")
    hashes={hashlib.sha256(text.replace("\n",end).encode()).hexdigest() for end in ("\n","\r\n")}
    assert report["policy_sha256"] in hashes
    assert len(study["test"])==report["order_count"]==len(report["tests"])==3
    assert len({r["seed"] for r in report["tests"]})==3
    for test,planned in zip(report["tests"],study["test"]):
        assert all(test[k]==v for k,v in planned.items())
        assert test["seed"] not in model["training_seeds"]
        for cup,target in study["goals_ml"].items():
            assert test["gates"][cup]["correct_dose"]==(abs(test["final_ml"][cup]-target)<=.5)
        assert test["passed"]==(test["camera_layout"]==test["layout"] and all(all(g.values()) for g in test["gates"].values())
            and 0<=test["outside_final"]<=1 and 0<=test["peak_sampled_spill"]<=1)
    assert report["pass_count"]==sum(t["passed"] for t in report["tests"])
    for name in SOURCES:
        path=root/FOLDER/name
        assert path.is_file()
        if name.endswith(".py"):
            compile(path.read_text("utf8"),str(path),"exec")
