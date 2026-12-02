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


ADAPTIVE_CODE = (CUPS + "train_adaptive_regrasp.bat", CUPS + "play_adaptive_regrasp.bat",
                 *(COURSE + name for name in ("ADAPTIVE_REGRASP.md", "adaptive_regrasp.py",
                                               "regrasp_cell.py", "regrasp_policy.py", "review_adaptive.py")))
ADAPTIVE_RESULT = "results/franka_cup_regrasp_20261202.json"
ADAPTIVE_MODEL = COURSE + "models/regrasp_candidate_20261202.json"


DIRECTION_CODE = (CUPS + "train_three_cup_directions.bat",
                  *(COURSE + name for name in ("train_cup_directions.py", "directional_cell.py",
                                                "review_cup_directions.py", "THREE_CUP_DIRECTIONS.md")))
DIRECTION_RESULT = "results/franka_three_cup_directions_20261202.json"
DIRECTION_FIGURE = "docs/images/franka_three_cup_directions.png"


def prepare(workspace):
    files = [(name, (workspace / name).read_bytes()) for name in PUBLIC]
    # Local scene links are workstation-specific. Point readers at the published sources.
    local_index = "[按实验找 Python 源码和 USDC 场景](FILES.md)"
    public_index = "[按实验找 Python 源码和场景说明](../docs/EXPERIMENT_SOURCES.md)"
    for i, (name, data) in enumerate(files):
        if name == LAB + "README.md":
            files[i] = (name, data.replace(local_index.encode(), public_index.encode()))
    files.append((RESULT, (workspace / "training_lab/runs/cup_handling/study_003/reviewed.json").read_bytes()))
    for name in ADAPTIVE_CODE:
        content = (workspace / name).read_bytes()
        if name.endswith(".py"):
            content = content.rstrip(b"\r\n") + b"\n"
        files.append((name, content))
    recorded = workspace / "training_lab/runs/cup_handling/adaptive_regrasp/round_000001"
    files.extend(((ADAPTIVE_RESULT, (recorded / "reviewed.json").read_bytes()),
                  (ADAPTIVE_MODEL, (recorded / "candidate.json").read_bytes())))
    from random_cups_bundle import prepare as prepare_random_cups
    files.extend(prepare_random_cups(workspace))
    direction_run = workspace / "training_lab/runs/cup_handling/independent_directions/round_000001"
    files.extend((name, (workspace / name).read_bytes()) for name in DIRECTION_CODE)
    files.append((DIRECTION_RESULT, (direction_run / "reviewed.json").read_bytes()))
    files.append((DIRECTION_FIGURE, (direction_run / "corrections.png").read_bytes()))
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

    for name in ADAPTIVE_CODE:
        path = repo / name
        assert path.is_file(), name
        if path.suffix == ".py":
            compile(path.read_text("utf8"), name, "exec")
    review = json.loads((repo / ADAPTIVE_RESULT).read_text("utf8"))
    assert review["protocol"] == "adaptive_rgb_fk_regrasp_v1" and review["combined_orders"] == 48
    assert matches(repo / ADAPTIVE_MODEL, review["candidate_sha"])
    policy = json.loads((repo / ADAPTIVE_MODEL).read_text("utf8"))
    assert policy["kind"] == "rgb_fk_regrasp_mm_v1" and review["threshold_mm"] == policy["threshold_mm"]
    assert review["fitted_first_approaches"] == policy["training_samples"]
    gates = []
    for split, n in (("validation", 6), ("test", 12)):
        parent, candidate = (review["groups"][split][r] for r in ("parent", "candidate"))
        for m in (candidate, parent):
            assert m["orders"] == n and 0 <= m["passed"] <= n and 0 <= m["tipped"] <= n
            assert 3*m["passed"] <= m["placed"] <= 3*n
        gates.append(candidate["passed"] > parent["passed"] and candidate["tipped"] < parent["tipped"])
    assert review["promoted"] == all(gates)
    from random_cups_bundle import check as check_random_cups
    check_random_cups(repo)
    for name in DIRECTION_CODE:
        assert (repo / name).is_file(), name
        if name.endswith(".py"):
            compile((repo / name).read_text("utf8"), name, "exec")
    directions = json.loads((repo / DIRECTION_RESULT).read_text("utf8"))
    assert directions["protocol"] == "three_cup_independent_directions_v1"
    assert directions["simulations"] == 50 and directions["distinct_layouts"] == 25
    assert directions["train_samples"] == 30 and matches(repo / ADAPTIVE_MODEL, directions["parent_sha"])
    assert (repo / DIRECTION_FIGURE).read_bytes().startswith(bytes.fromhex("89504e470d0a1a0a"))
    for role, group in directions["groups"]["test"].items():
        assert group["orders"] == 10 and 0 <= group["passed"] <= group["orders"]
        assert sum(directions["heldout_first_approach"][role]["placed_by_cup"].values()) == group["placed"]
    assert directions["promoted"] == all(
        directions["groups"][s]["candidate"]["passed"] > directions["groups"][s]["parent"]["passed"]
        and directions["groups"][s]["candidate"]["tipped"] < directions["groups"][s]["parent"]["tipped"]
        for s in ("validation", "test"))
