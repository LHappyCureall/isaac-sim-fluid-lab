"""Publish only the tabletop sorting implementation, checkpoint, image and audited aggregate."""
import hashlib
import json

import conveyor_dec04_results
import conveyor_dec05_results
import conveyor_fast_soft_results
import conveyor_hyper_results
import conveyor_refined_result
import conveyor_spline_results
import conveyor_spline_v8_results
import conveyor_route_b_results
import conveyor_route_b_v8_results
import conveyor_cnn_residual_results

LAB = "training_lab/tabletop_sorting/"
FILES = ("README.md", "sort_vision.py", "sort_scene.py", "run_sorting.py", "review_sorting.py",
         "play_tabletop_sorting.bat", "train_tabletop_sorting.bat", "sorting_model.json", "demo_overview.png")
RESULT = "results/franka_tabletop_sorting_20261202.json"
CLUTTER_FILES = (
    "audit_sorting_pairs.py", "clutter_counts.py", "clutter_experience.py", "clutter_incremental_policy.py",
    "clutter_scene.py", "clutter_stock.py", "clutter_trials.py", "clutter_vision.py", "incremental_sorting.py",
    "review_clutter_sorting.py", "run_clutter_sorting.py", "play_clutter_sorting.bat", "train_clutter_next.bat",
    "train_clutter_sorting.bat", "clutter_results_20261202.png",
)
CLUTTER_RESULT = "results/clutter_sorting_20261202.json"
BRISK_ARCHIVE = LAB + "research/brisk_20261204/"
BRISK_STUDY = "conveyor_fast_landing_20261203_233816_415338/source_snapshot/"
BRISK_FILES = (
    (BRISK_STUDY + "trial.py", "5e6a2d0b5d37031060cf003368749e80dae23835dcf5d880ce09835526b3ae9a"),
    (BRISK_STUDY + "design.json", "c9032ca7b2e8d149034c319a54c57d1f3602d6dbd915195c78f3dbc3865f7360"),
    ("prior_refined_comparison_20261203_233816_415338/compare_previous.py",
     "1b12678d5d43a9f232ac27f31ee4fd4eca9cbab93cae6aea403f7ed2634a569c"),
)
CONVEYOR_FILES = (
    "run_conveyor_sorting.py", "conveyor_sorting_scene.py", "train_conveyor_sorting.py",
    "conveyor_efficiency.py", "conveyor_round_training.py", "conveyor_general_stock.py",
    "conveyor_general_training.py", "conveyor_shape_classifier.py", "train_conveyor_shape_vision.py",
    "train_conveyor_continuation.py", "train_conveyor_height.py", "conveyor_outline_features.py",
    "collect_conveyor_outlines.py", "conveyor_refined_vision.py", "conveyor_box_landing.py",
    "train_conveyor_refined.py", "start_conveyor_refined.py", "play_conveyor_sorting.bat",
    "train_conveyor_sorting.bat", "train_conveyor_shape_vision.bat", "train_conveyor_refined.bat",
    "conveyor_landing_choice.py", "train_conveyor_landing_choice.py", "review_conveyor_landing_choice.py",
    "train_conveyor_landing_choice.bat", "conveyor_barrel_refinement.py", "conveyor_early_scan.py",
    "conveyor_landing_guard.py", "train_conveyor_recovery.py", "review_conveyor_recovery.py",
    "train_conveyor_recovery.bat", "conveyor_dome_refinement.py", "conveyor_landing_2d.py",
    "train_conveyor_landing_2d.py", "review_conveyor_landing_2d.py", "train_conveyor_landing_2d.bat",
    "conveyor_soft_motion.py", "train_conveyor_fast_soft.py", "review_conveyor_fast_soft.py",
    "train_conveyor_fast_soft.bat", "conveyor_spline_motion.py", "train_conveyor_spline.py",
    "review_conveyor_spline.py", "train_conveyor_spline.bat", "conveyor_visual_settle.py",
    "conveyor_residual_toss.py", "train_conveyor_route_b.py",
    "conveyor_cnn_residual.py", "train_conveyor_cnn_residual.py",
)
ROUNDS = (
    ("fixed_16_36", "clutter_increment_20261202_170541_470507", "b7f4d934989414ffdaec388c091a6b2899fb3c2ba6a2964adaca5800151b13b8"),
    ("range_1_36", "clutter_increment_20261202_175801_214910", "3c67195debe27bd5909f33c2511a268e42a001d4c60b0c7adc8f9dc8679e94a2"),
    ("range_1_36_round_2", "clutter_increment_20261202_230543_112012", "6fc186dea092750b40fbff81bf7a06c0561dd59489d6cce201fbfea290cdac5a"),
)


def aggregate_clutter(runs):
    result = {"verified_on": "2026-12-02", "rounds": {}}
    for label, directory, expected in ROUNDS:
        source = runs / directory
        raw = (source / "summary.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Review the changed sorting summary for {label}")
        summary = json.loads(raw)
        audit = json.loads((source / "audit.json").read_bytes())
        if not audit["paired_layouts_and_contact_scores_verified"] or audit["candidate_sha"] != summary["candidate_sha"]:
            raise ValueError(f"Sorting audit and candidate disagree for {label}")
        row = {k: summary[k] for k in ("selected","candidate_sha","baseline_sha","val_pass","test_pass",
                                      "promoted","validation","test")}
        row["verified_attempts"] = audit["verified_attempts"]
        row["held_out_tables_per_role"] = sum(group["tables"] for group in row["test"]["baseline"].values())
        if not row["held_out_tables_per_role"]:
            if row["val_pass"] or row["test_pass"] or row["promoted"]:
                raise ValueError(f"Missing held-out evidence for {label}")
            row["test"] = {"baseline": {}, "candidate": {}}
            row["test_pass"] = None
        result["rounds"][label] = row
    return (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf8")


def brisk_archive(runs):
    files = []
    for relative, expected in BRISK_FILES:
        source = runs / relative
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Review changed brisk archive source: {relative}")
        if source.name == "trial.py":
            # SDK assets belong to the installed simulator. Experiments and runs belong to the checkout.
            replacements = (
                (b'Path(os.environ.get("ISAAC_PATH", "C:/omninverse"))',
                 b'Path(os.environ.get("ISAAC_PATH") or os.environ["ISAAC_SIM_ROOT"])'),
                (b'project = sdk / "training_lab/tabletop_sorting"', b'project = HERE.parents[1]'),
                (b'root = project.parents[1]\n    robot_usd =', b'root = Path(os.environ["ISAAC_PATH"])\n    robot_usd ='),
            )
            raw = raw.replace(b"\r\n", b"\n")
            for old, new in replacements:
                if raw.count(old) != 1:
                    raise ValueError("Review the brisk driver path conversion")
                raw = raw.replace(old, new)
        files.append((BRISK_ARCHIVE + source.name, raw.rstrip(b"\r\n") + b"\n"))
    return files


def prepare(workspace):
    files = [(LAB+n, (workspace/LAB/n).read_bytes()) for n in FILES+CLUTTER_FILES]
    for name in CONVEYOR_FILES:
        raw = (workspace / LAB / name).read_bytes()
        ending = b"\r\n" if raw.endswith(b"\r\n") else b"\n"
        files.append((LAB + name, raw.rstrip(b"\r\n") + ending))
    run = workspace/"training_lab/runs/tabletop_sorting/train_20261202_005900_060988"
    files.append((RESULT, (run/"reviewed.json").read_bytes()))
    files.append((CLUTTER_RESULT, aggregate_clutter(run.parent)))
    files.extend(brisk_archive(run.parent))
    files.append(conveyor_refined_result.prepare(workspace))
    files.append(conveyor_dec04_results.prepare(workspace))
    files.append(conveyor_dec05_results.prepare(workspace))
    files.append(conveyor_fast_soft_results.prepare(workspace))
    files.append(conveyor_hyper_results.prepare(workspace))
    files.append(conveyor_spline_results.prepare(workspace))
    files.append(conveyor_spline_v8_results.prepare(workspace))
    files.append(conveyor_route_b_results.prepare(workspace))
    files.append(conveyor_route_b_v8_results.prepare(workspace))
    files.append(conveyor_cnn_residual_results.prepare(workspace))
    return files


def check(repo):
    conveyor_refined_result.check(repo)
    conveyor_dec04_results.check(repo)
    conveyor_dec05_results.check(repo)
    conveyor_fast_soft_results.check(repo)
    conveyor_hyper_results.check(repo)
    conveyor_spline_results.check(repo)
    conveyor_spline_v8_results.check(repo)
    conveyor_route_b_results.check(repo)
    conveyor_route_b_v8_results.check(repo)
    conveyor_cnn_residual_results.check(repo)
    for relative, source_hash in BRISK_FILES:
        p = repo / BRISK_ARCHIVE / relative.rsplit("/", 1)[-1]
        expected = "22a366e13ce9dc3e4670901cbe89c8742a3ac35e4aaf63845f2631d0252fac24" if p.name == "trial.py" else source_hash
        public = p.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(public).hexdigest() != expected:
            raise ValueError(f"Changed published brisk archive file: {p.name}")
        if p.suffix == ".py":
            compile(public, p.name, "exec")
        else:
            assert set(json.loads(public)["profiles"]) == {"mild", "brisk"}
    for n in FILES+CLUTTER_FILES+CONVEYOR_FILES:
        p = repo/LAB/n
        assert p.is_file(), n
        if n.endswith(".py"):
            compile(p.read_text("utf8"), n, "exec")
    assert (repo/LAB/"demo_overview.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    clutter = json.loads((repo/CLUTTER_RESULT).read_text("utf8"))["rounds"]
    for label, _, _ in ROUNDS:
        row = clutter[label]
        assert row["verified_attempts"] > 0 and not row["promoted"]
        for n, base in row["test"]["baseline"].items():
            new = row["test"]["candidate"][n]
            assert new["count"] == base["count"] == int(n)*base["tables"] and new["tables"] == base["tables"]
            assert all(0 <= r["strict"] <= r["correct"] <= r["count"] - r["wrong"] for r in (base,new))
    data = json.loads((repo/RESULT).read_text("utf8"))
    raw = (repo/LAB/"sorting_model.json").read_bytes().replace(b"\r\n",b"\n")
    assert data["model_sha256"] in {hashlib.sha256(b).hexdigest() for b in (raw,raw.replace(b"\n",b"\r\n"))}
    assert data["physical_toss_attempts"] == 108
    assert set(data["catalog_counts"].values()) == {3} and len(data["catalog_counts"]) == 12
    assert sum(data["passed_per_type"].values()) == data["test"]["passed"]
    for group in (data["validation"],data["test"],*data["latency_50ms"].values()):
        assert 0 <= group["passed"] <= group["dynamic"] <= group["lifted"] <= group["objects"]
        assert group["passed"] <= group["classified"] <= group["detected"] <= group["objects"]
