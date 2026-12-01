"""Publish only the tabletop sorting implementation, checkpoint, image and audited aggregate."""
import hashlib
import json

LAB = "training_lab/tabletop_sorting/"
FILES = ("README.md", "sort_vision.py", "sort_scene.py", "run_sorting.py", "review_sorting.py",
         "play_tabletop_sorting.bat", "train_tabletop_sorting.bat", "sorting_model.json", "demo_overview.png")
RESULT = "results/franka_tabletop_sorting_20261202.json"


def prepare(workspace):
    files = [(LAB+n, (workspace/LAB/n).read_bytes()) for n in FILES]
    run = workspace/"training_lab/runs/tabletop_sorting/train_20261202_005900_060988"
    files.append((RESULT, (run/"reviewed.json").read_bytes()))
    return files


def check(repo):
    for n in FILES:
        p = repo/LAB/n
        assert p.is_file(), n
        if n.endswith(".py"):
            compile(p.read_text("utf8"), n, "exec")
    assert (repo/LAB/"demo_overview.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    data = json.loads((repo/RESULT).read_text("utf8"))
    raw = (repo/LAB/"sorting_model.json").read_bytes().replace(b"\r\n",b"\n")
    assert data["model_sha256"] in {hashlib.sha256(b).hexdigest() for b in (raw,raw.replace(b"\n",b"\r\n"))}
    assert data["physical_toss_attempts"] == 108
    assert set(data["catalog_counts"].values()) == {3} and len(data["catalog_counts"]) == 12
    assert sum(data["passed_per_type"].values()) == data["test"]["passed"]
    for group in (data["validation"],data["test"],*data["latency_50ms"].values()):
        assert 0 <= group["passed"] <= group["dynamic"] <= group["lifted"] <= group["objects"]
        assert group["passed"] <= group["classified"] <= group["detected"] <= group["objects"]
