"""Explicit public files for the empty-cup task and its frozen filling predecessor."""
import hashlib
import json

FOLDER = "projects/franka_cup_orders/"
ARCHIVE = FOLDER + "archive/filling_20261201/"
ARCHIVED_SOURCES = ("order_scene.py", "run_order.py", "fit_meter.py", "review_orders.py",
                    "study.json", "order_policy.json", "README.md")
ARCHIVED_RESULT = "results/franka_cup_orders_20261201.json"
RESULT = "results/franka_cup_transport_20261201.json"
ACTIVE = ("order_scene.py", "run_order.py", "review_transport.py", "README.md", "camera.png")


def prepare(workspace):
    files = []
    for name in (*ARCHIVED_SOURCES, "camera.png"):
        relative = ARCHIVE + name
        data = (workspace / relative).read_bytes()
        if name.endswith(".py") or name == "study.json":
            data = data.rstrip(b"\r\n") + b"\n"
        files.append((relative, data))
    for name in ACTIVE:
        relative = FOLDER + name
        files.append((relative, (workspace / relative).read_bytes()))
    for src, dest in (("training_lab/cup_handling/play_franka_cup_orders.bat", "training_lab/cup_handling/play_franka_cup_orders.bat"),
                      ("droplet_out/franka_cup_transport/reviewed.json", RESULT),
                      ("droplet_out/franka_cup_orders/reviewed.json", ARCHIVED_RESULT)):
        data = (workspace / src).read_bytes()
        if src.endswith(".bat"):
            data = data.rstrip(b"\r\n") + b"\n"
        files.append((dest, data))
    return files


def check(root):
    check_filling_archive(root)
    report = json.loads((root / RESULT).read_text("utf8"))
    assert report["kind"] == "three_empty_cup_transport_v1"
    orders = report["orders"]
    assert report["total"] == len(orders) == len({o["seed"] for o in orders}) == 3
    assert report["passed"] == sum(o["passed"] for o in orders)
    for order in orders:
        assert sorted(order["layout"]) == sorted(order["sequence"]) == list("ABC")
        assert abs(order["steps"] / 120 - order["physics_s"]) < 1e-8
        assert order["particle_systems"] == [] and order["dispenser_prims"] == []
        for name, digest in order["source_sha256"].items():
            text = (root / FOLDER / name).read_text("utf8")
            assert digest in {hashlib.sha256(text.replace("\n", eol).encode()).hexdigest() for eol in ("\n", "\r\n")}
        for cup in order["cups"].values():
            assert cup["carry_ok"] == (cup["min_carry_lift_mm"] >= 50 and cup["bilateral_fraction"] >= .8)
            if cup["final_slot_ok"]:
                assert cup["final_slot_error_mm"] <= 8
        assert order["passed"] == (order["camera_layout"] == order["layout"] and set(order["cups"]) == set("ABC")
                                   and all(c["carry_ok"] and c["stable_after_release"] and c["final_slot_ok"]
                                           for c in order["cups"].values()))
    for name in ACTIVE:
        path = root / FOLDER / name
        assert path.is_file()
        if name.endswith(".py"):
            compile(path.read_text("utf8"), str(path), "exec")


def check_filling_archive(root):
    model=json.loads((root/ARCHIVE/"order_policy.json").read_text("utf8"))
    report=json.loads((root/ARCHIVED_RESULT).read_text("utf8"))
    study=json.loads((root/ARCHIVE/"study.json").read_text("utf8"))
    assert model["kind"]=="three_cup_metering_v1" and set(model["lead_ml"])==set("ABC")
    for name,digest in model["simulation_source_sha256"].items():
        data=(root/ARCHIVE/name).read_bytes()
        assert digest in {hashlib.sha256(data).hexdigest(),hashlib.sha256(data+b"\n").hexdigest()}
    assert (root/ARCHIVE/"camera.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert set(model["training_seeds"])=={r["seed"] for r in study["calibration"]}
    text=(root/ARCHIVE/"order_policy.json").read_text("utf8")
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
    for name in ARCHIVED_SOURCES:
        path=root/ARCHIVE/name
        assert path.is_file()
        if name.endswith(".py"):
            compile(path.read_text("utf8"),str(path),"exec")
