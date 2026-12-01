"""Explicit public inputs for the Franka cup handling experiment."""
import hashlib
import json


FOLDER = "projects/franka_cup_cell/"
SOURCES = ("run_cell.py", "cup_scene.py", "calibrate.py", "review_cell.py", "policy.json", "README.md")
RESULT = "results/franka_cup_cell_20261201.json"
PREVIEW = "docs/images/franka_cup_cell_pick.png"


def prepare(workspace):
    paths = {FOLDER + name: FOLDER + name for name in SOURCES}
    paths["training_lab/cup_handling/play_franka_cup_cell.bat"] = "training_lab/cup_handling/play_franka_cup_cell.bat"
    paths["droplet_out/franka_cup_cell/study_001/reviewed.json"] = RESULT
    files = []
    for source, target in paths.items():
        content = (workspace/source).read_text(encoding="utf-8-sig")
        if target == FOLDER + "README.md":
            for local, public in (("demo_001/carry_empty.png", PREVIEW), ("study_001/reviewed.json", RESULT)):
                link = "../../droplet_out/franka_cup_cell/" + local
                if content.count(link) != 1:
                    raise ValueError("Review the cup cell README media/results links before syncing")
                content = content.replace(link, "../../"+public)
        files.append((target,content.encode("utf8")))
    files.append((PREVIEW, (workspace/"droplet_out/franka_cup_cell/demo_001/carry_empty.png").read_bytes()))
    return files


def check(root):
    for name in SOURCES:
        p = root / FOLDER / name
        assert p.is_file(), name
        if p.suffix == ".py":
            compile(p.read_text("utf8"),str(p),"exec")
    report = json.loads((root/RESULT).read_text("utf8"))
    policy = json.loads((root/FOLDER/"policy.json").read_text("utf8"))
    assert (root/PREVIEW).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert policy["kind"] == "cup_cell_contact_grip_v1"
    assert policy["jaw_mm"] == report["selected_jaw_mm"]
    assert report["count_train"] == 4 and report["count_test"] == len(report["test"]) == 3
    seeds = {r["seed"] for r in report["test"]}
    assert len(seeds) == 3 and not seeds.intersection(policy["train_seeds"])
    assert all(all(r["gates"].values()) == r["passed"] for r in report["test"])
    assert sum(r["passed"] for r in report["test"]) == report["test_passes"]
    # The local study saved JSON in Windows text mode. Git may normalize EOLs.
    content = (root/FOLDER/"policy.json").read_text("utf8")
    assert report["policy_sha256"] in {hashlib.sha256(content.replace("\n",eol).encode()).hexdigest()
                                       for eol in ("\n","\r\n")}
