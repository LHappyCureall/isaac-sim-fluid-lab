"""Public entries for empty-cup manipulation. Private per-order observations stay local."""
import hashlib
import json

LAB = "training_lab/"
CUPS = LAB + "cup_handling/"
COURSE = CUPS + "vision_training/"
RESULT = "results/franka_visual_cup_study_003.json"
PUBLIC = (LAB + "README.md", CUPS + "play_visual_cups.bat", CUPS + "train_visual_cups.bat",
          *(COURSE + name for name in ("README.md", "cell.py", "train.py", "vision.py", "plan.json", "review.py")),
          *(COURSE + "models/" + name for name in ("camera_model.json", "retry_model.json", "belt_model.json")))


def prepare(workspace):
    files = [(name, (workspace / name).read_bytes()) for name in PUBLIC]
    # Local scene links are workstation-specific. Point readers at the published sources.
    local_index = "[按实验找 Python 源码和 USDC 场景](FILES.md)"
    public_index = "[按实验找 Python 源码和场景说明](../docs/EXPERIMENT_SOURCES.md)"
    for i, (name, data) in enumerate(files):
        if name == LAB + "README.md":
            files[i] = (name, data.replace(local_index.encode(), public_index.encode()))
    files.append((RESULT, (workspace / "training_lab/runs/cup_handling/study_003/reviewed.json").read_bytes()))
    return files


def matches(path, digest):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return any(hashlib.sha256(b).hexdigest() == digest for b in (raw, lf, lf.replace(b"\n", b"\r\n")))


def check(repo):
    for name in PUBLIC:
        if not (repo / name).is_file():
            raise ValueError("Missing " + name)
    data = json.loads((repo / RESULT).read_text("utf8"))
    assert data["kind"] == "franka_empty_cup_rgb_regrasp_conveyor_v1"
    for stage, file, groups in (
        ("localization", "camera_model.json", {"test_visual":20, "test_fixed":20}),
        ("recovery", "retry_model.json", {"development_visual":4, "test_visual":6, "test_retry":6}),
        ("conveyor", "belt_model.json", {"development_indexed":2, "test_indexed":4,
                                         "development_moving":6, "test_moving":6}),
    ):
        result = data["stages"][stage]
        assert result["orders"] == sum(groups.values())
        assert matches(repo / COURSE / "models" / file, result["model_sha256"])
        for name, sha in result["sources"].items():
            path = repo / COURSE / name
            if name == "train.py":
                # The tested runner's only post-study change is the default output location.
                # Match the recorded study source for both Windows and Git line endings.
                runner_bytes = path.read_bytes().replace(b'\r\n', b'\n')
                where = b'sdk/"training_lab/runs/cup_handling"'
                assert runner_bytes.count(where) == 1
                original = runner_bytes.replace(where, b'sdk/"droplet_out/franka_visual_training"')
                assert sha in {hashlib.sha256(original).hexdigest(), hashlib.sha256(original.replace(b"\n",b"\r\n")).hexdigest()}
            else:
                assert matches(path, sha), name
        for key, size in groups.items():
            group = result["groups"][key]
            assert group["orders"] == size and 0 <= group["passed"] <= size
            assert 0 <= group["rescued"] <= group["retries"] <= group["cups_attempted"]
            if group["cups_placed"]:
                assert group["worst_placed_error_mm"] <= 8.001
    assert data["stages"]["localization"]["validation_orders"] == 6
