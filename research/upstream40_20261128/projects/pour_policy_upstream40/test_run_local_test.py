"""CPU contracts for formal upstream40 stages; synthetic files are not physics."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import run_local_test as runner
import task_score_local as task_score

ROOT = Path(__file__).resolve().parents[2]
TEST_TEMP = Path(__file__).resolve().parent / "_cpu_formal_test_temp"
TEST_TEMP.mkdir(exist_ok=True)


def profiles(reserve=6.):
    fixed = {"enable_retry": True, "first_approach_tilt_deg": 87.1,
             "retry_approach_tilt_deg": 87.2, "coarse_dose_tilt_deg_s": 24.8}
    return {"baseline": {**fixed, "coarse_retract_tilt_deg_s": None,
        "coarse_retract_u_accel_cap": 6., "coarse_stop_reserve_ml": 0.},
        "candidate": {**fixed, "coarse_retract_tilt_deg_s": 29.,
        "coarse_retract_u_accel_cap": 3., "coarse_stop_reserve_ml": reserve}}


def matrix(stage="validation", reserve=6.):
    declaration = profiles(reserve)
    seeds = runner.VALIDATION_SEEDS if stage == "validation" else runner.TEST_SEEDS
    return {"draft": False, "stage": stage, "profiles": declaration,
        "cases": [{"case_id": f"synthetic_{stage}_{role}_s{seed}", "target_ml": 40., "seed": seed,
            "role": role, "candidate_id": role, "profile_key": role,
            "split": "development" if stage == "validation" else "test", "policy": dict(declaration[role])}
            for seed in seeds for role in ("baseline", "candidate")]}


def plan():
    protection = ROOT / "projects/pour_policy_upstream40/proposed_protection.json"
    return {"kind": runner.PLAN_KIND, "draft": False, "target_ml": 40., "task": dict(runner.TASK),
        "maximum_actual_cases": 24, "maximum_engineering_cases": 21,
        "initial_engineering_cases": 5, "maximum_local_engineering_cases": 16,
        "engineering_plan_file": "projects/pour_policy_upstream40/engineering_plan_002.json",
        "engineering_plan_raw_sha256": runner.sha(ROOT / "projects/pour_policy_upstream40/engineering_plan_002.json"),
        "stages": {"validation": {"cases": 4, "seeds": list(runner.VALIDATION_SEEDS)},
                   "test": {"cases": 20, "seeds": list(runner.TEST_SEEDS)}},
        "protected_file_count": 66, "protected_versions_file": protection.relative_to(ROOT).as_posix(),
        "protected_versions_raw_sha256": runner.sha(protection)}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def checkpoint_fixture(folder, *, stage="validation"):
    declared = profiles()
    inventories = {key: {"synthetic": "a" * 64} for key in
        ("source_sha256", "input_sha256", "gui_sha256", "protected_file_sha256")}
    selection = {"kind": "upstream40_local_engineering_selection_v1", "engineering_gate_passed": True,
        "created_at_utc": "2026-11-27T00:00:00+00:00",
        "selected_profile_key": "candidate", "profiles": declared, "selected_coarse_stop_reserve_ml": 6., "selected_coarse_retract_tilt_deg_s": 29.,
        "test_used_for_selection": False, **inventories}
    write(folder / "engineering_selection.json", selection)
    current = matrix(stage)
    current["engineering_selection_sha256"] = runner.sha(folder / "engineering_selection.json")
    if stage == "test":
        strategy = {"kind": "upstream40_local_frozen_strategy_v1", "validation_gate_passed": True,
            "created_at_utc": "2026-11-27T00:01:00+00:00",
            "selected_profile_key": "candidate", "profiles": declared,
            "engineering_selection_sha256": current["engineering_selection_sha256"],
            "test_used_for_selection": False, **inventories}
        write(folder / "fixed_strategy.json", strategy)
        current["fixed_strategy_sha256"] = runner.sha(folder / "fixed_strategy.json")
    return current, declared, inventories


class Contract(unittest.TestCase):
    def test_all_seven_parameters_are_explicit_and_actual_target_is_not_shifted(self):
        self.assertEqual(runner.validate_profiles(profiles()), profiles())
        for declaration in profiles().values():
            self.assertEqual(set(declaration), runner.POLICY_KEYS)
            self.assertEqual(declaration["first_approach_tilt_deg"], 87.1)
        for key, value in (("first_approach_tilt_deg", 87.), ("coarse_dose_tilt_deg_s", 25.6),
                ("retry_approach_tilt_deg", 87.3), ("enable_retry", False),
                ("coarse_stop_reserve_ml", 12.001), ("coarse_stop_reserve_ml", True)):
            declaration = profiles(); declaration["candidate"][key] = value
            with self.assertRaises(ValueError):
                runner.validate_profiles(declaration)
        declaration = profiles(); declaration["baseline"]["coarse_stop_reserve_ml"] = 1.
        with self.assertRaises(ValueError):
            runner.validate_profiles(declaration)

    def test_only_declared_local_retract_interval_and_fixed_acceleration_are_allowed(self):
        for speed in (28., 29., 30., 31.):
            declaration = profiles()
            declaration["candidate"]["coarse_retract_tilt_deg_s"] = speed
            runner.validate_profiles(declaration)
        for speed in (27.99, 31.01, True):
            declaration = profiles()
            declaration["candidate"]["coarse_retract_tilt_deg_s"] = speed
            with self.assertRaises(ValueError):
                runner.validate_profiles(declaration)

    def test_exact_formal_four_and_twenty_fresh_conditions_no_engineering_rows(self):
        for stage, count in (("validation", 4), ("test", 20)):
            self.assertEqual(len(runner.validate_matrix(matrix(stage))), count)
        for mutate in (lambda item: item.update(stage="engineering"),
                lambda item: item["cases"].pop(),
                lambda item: item["cases"][0].update(seed=199308),
                lambda item: item["cases"][0].update(target_ml=34.),
                lambda item: item["cases"][0].update(split="test")):
            current = matrix(); mutate(current)
            with self.assertRaises(ValueError):
                runner.validate_matrix(current)

    def test_duplicate_or_per_seed_reselected_profile_is_rejected(self):
        current = matrix()
        current["cases"][1] = copy.deepcopy(current["cases"][0])
        with self.assertRaises(ValueError):
            runner.validate_matrix(current)
        current = matrix()
        current["cases"][-1]["policy"]["coarse_stop_reserve_ml"] = 10.
        with self.assertRaises(ValueError):
            runner.validate_matrix(current)

    def test_formal24_and_separate_initial5_local16_cannot_be_conflated(self):
        self.assertEqual(runner.validate_plan(plan()), plan())
        for mutate in (lambda item: item.update(draft=True),
                lambda item: item.update(maximum_actual_cases=38),
                lambda item: item.update(maximum_engineering_cases=999),
                lambda item: item["task"].update(absolute_tolerance_ml=1.),
                lambda item: item["stages"]["test"].update(seeds=list(range(199301, 199311)))):
            current = plan(); mutate(current)
            with self.assertRaises(ValueError):
                runner.validate_plan(current)

    def test_missing_final_inputs_fail_closed_before_any_output_or_sdk(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            folder = Path(temporary)
            write(folder / "profiles.json", {"kind": runner.PROFILE_KIND, "profile_id": "synthetic",
                "profiles": profiles()})
            with mock.patch.object(runner, "HERE", folder):
                with self.assertRaisesRegex(ValueError, "finalized input/checkpoint is missing"):
                    runner.formal_inventory(folder / "profiles.json")
            self.assertEqual({item.name for item in folder.iterdir()}, {"profiles.json"})

    def test_cpu_inventory_needs_no_checkpoint_or_physics_and_keeps_authentic_maps(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            folder = Path(temporary)
            current_plan = plan()
            local_plan = folder / "engineering_plan_002.json"
            local_plan.write_bytes((ROOT / current_plan["engineering_plan_file"]).read_bytes())
            current_plan["engineering_plan_file"] = local_plan.relative_to(ROOT).as_posix()
            write(folder / "experiment_plan_002.json", current_plan)
            write(folder / "profiles.json", {"kind": runner.PROFILE_KIND, "profile_id": "synthetic",
                "profiles": profiles()})
            before = {item.name for item in folder.iterdir()}
            with mock.patch.object(runner, "HERE", folder):
                inventory = runner.formal_inventory(folder / "profiles.json")
            self.assertEqual(tuple(len(inventory[key]) for key in inventory), (31, 10, 3, 66))
            self.assertEqual(set(inventory), {"source_sha256", "input_sha256", "gui_sha256", "protected_file_sha256"})
            self.assertIn("projects/pour_policy_balanced40/balanced_control.py", inventory["source_sha256"])
            self.assertIn("projects/pour_policy_upstream40/upstream_control.py", inventory["source_sha256"])
            self.assertIn("projects/pour_policy_upstream40/upstream_gate_control.py", inventory["source_sha256"])
            self.assertIn("projects/pour_policy_upstream40/upstream_local_control.py", inventory["source_sha256"])
            for name in ("experiment_plan_002.json", "engineering_plan_002.json"):
                relative = (folder / name).relative_to(ROOT).as_posix()
                self.assertEqual(inventory["input_sha256"][relative], runner.sha(folder / name))
            self.assertNotIn("projects/pour_policy_upstream40/diagnostic_env.py", inventory["source_sha256"])
            self.assertEqual(before, {item.name for item in folder.iterdir()})

    def test_every_formal_stage_requires_frozen_passing_engineering_selection(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            folder = Path(temporary)
            current, declaration, inventories = checkpoint_fixture(folder)
            selection, strategy = runner.preflight_checkpoint(folder, current, declaration, inventories)
            self.assertEqual(selection["selected_profile_key"], "candidate")
            self.assertIsNone(strategy)
            selection["engineering_gate_passed"] = False
            write(folder / "engineering_selection.json", selection)
            current["engineering_selection_sha256"] = runner.sha(folder / "engineering_selection.json")
            with self.assertRaisesRegex(ValueError, "engineering gate/previous choice"):
                runner.preflight_checkpoint(folder, current, declaration, inventories)

    def test_formal_maps_cannot_be_rebound_to_different_engineering_harness(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            folder = Path(temporary)
            current, declaration, inventories = checkpoint_fixture(folder)
            selection = runner.read(folder / "engineering_selection.json")
            selection["source_sha256"]["diagnostic_harness"] = "b" * 64
            write(folder / "engineering_selection.json", selection)
            current["engineering_selection_sha256"] = runner.sha(folder / "engineering_selection.json")
            with self.assertRaisesRegex(ValueError, "Formal inventory changed"):
                runner.preflight_checkpoint(folder, current, declaration, inventories)

    def test_test_requires_unchanged_post_validation_freeze_not_a_fallback(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            folder = Path(temporary)
            current, declaration, inventories = checkpoint_fixture(folder, stage="test")
            self.assertIsNotNone(runner.preflight_checkpoint(folder, current, declaration, inventories)[1])
            strategy = runner.read(folder / "fixed_strategy.json")
            strategy["selected_profile_key"] = "baseline"
            write(folder / "fixed_strategy.json", strategy)
            current["fixed_strategy_sha256"] = runner.sha(folder / "fixed_strategy.json")
            with self.assertRaisesRegex(ValueError, "retuned, replaced"):
                runner.preflight_checkpoint(folder, current, declaration, inventories)

    def test_future_or_reversed_freeze_times_are_rejected_before_physics(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temporary:
            folder = Path(temporary)
            current, declaration, inventories = checkpoint_fixture(folder, stage="test")
            strategy = runner.read(folder / "fixed_strategy.json")
            strategy["created_at_utc"] = "2026-11-26T00:00:00+00:00"
            write(folder / "fixed_strategy.json", strategy)
            current["fixed_strategy_sha256"] = runner.sha(folder / "fixed_strategy.json")
            with self.assertRaisesRegex(ValueError, "freeze after engineering selection"):
                runner.preflight_checkpoint(folder, current, declaration, inventories)

    def test_actual_geometry_factory_uses_correct_actor_seed_and_original40_target(self):
        runner.dependencies()
        actor = runner.load("upstream_formal_cpu_test_actor", runner.HERE / "upstream_local_control.py")
        gm = runner.load("upstream_formal_cpu_test_geom", ROOT / "assets/robot_testtube_pour/scripts/mouth_pivot_lift_geometry.py")
        geometry = gm.load_geometry(gm.DEFAULT_CACHE_FILE, gm.DEFAULT_CACHE_SHA256)
        runner.CONTROL, runner.PROFILE = actor, {"profile_id": "synthetic_cpu_fixture"}
        runner.PROFILE_SHA256, runner.CURRENT_SEED = "a" * 64, 201101
        for role, policy in profiles().items():
            controller = runner.TargetPourController(geometry, 40., .0027, policy)
            self.assertEqual(controller.target_ml, 40.)
            self.assertEqual(controller.profile.target_ml, 40.)
            self.assertEqual(controller.status["upstream_local_condition_seed"], 201101)
            self.assertEqual(controller.policy.params, runner.COARSE)
            self.assertEqual(controller.profile.coarse_stop_reserve_ml, policy["coarse_stop_reserve_ml"])
            self.assertEqual(controller.source_time(0.), 0.)

    def test_primary_easy_and_original_strict_contract_remain_distinct(self):
        strict = {"valid_evidence": True, "dose_passed": False, "tolerance_ml": .04,
            "full_home_within_deadline": True, "spill_passed": True, "no_late_dose_change": True, "feasible": False}
        result = {"target_ml": 40., "received_ml": 39.5}
        self.assertTrue(task_score.assess(result, strict)["feasible"])
        self.assertFalse(strict["feasible"])
        self.assertEqual(strict["tolerance_ml"], .04)
        result["received_ml"] = 39.499999
        self.assertFalse(task_score.assess(result, strict)["feasible"])
        self.assertTrue(task_score.easy_assess(result, strict)["feasible"])
        for key in ("valid_evidence", "full_home_within_deadline", "spill_passed", "no_late_dose_change"):
            result["received_ml"] = 40.
            self.assertFalse(task_score.assess(result, {**strict, key: False})["feasible"])


if __name__ == "__main__":
    unittest.main()
