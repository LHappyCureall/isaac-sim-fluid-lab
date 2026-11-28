"""CPU-only engineering-gate/freeze contracts; fixtures are not liquid evidence."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import select_local_and_freeze as freeze


def case(seed, reserve=6., *, retract=29., amount=40., peak=0, elapsed=15., valid=True, home=True, late=True, role="candidate"):
    policy = freeze.profiles_for(reserve, retract)["candidate"] if role == "candidate" else freeze.baseline_policy()
    feasible = bool(valid and 39.5 <= amount <= 40.5 and peak <= 1 and elapsed <= 24. and home and late)
    strict = {"valid_evidence": valid}
    return {"episode_id": f"synthetic_r{reserve}_{seed}", "target_ml": 40., "seed": seed,
        "role": role, "split": "development", "declared_policy": policy,
        "result": {"target_ml": 40., "received_ml": amount, "physical_time_s": elapsed,
            "valid_physics": valid, "mass_conserved": valid, "all_states_finite": valid},
        "strict_assessment": strict,
        "refine_assessment": {"valid_evidence": valid, "maximum_all_label_spilled_particles": peak,
            "full_home_within_deadline": home, "no_late_dose_change": late, "tolerance_ml": .5,
            "dose_passed": 39.5 <= amount <= 40.5, "spill_passed": peak <= 1, "feasible": feasible}}


def group(reserve=6., **kwargs):
    return [case(seed, reserve, **kwargs) for seed in freeze.KNOWN_SEEDS]


class Guards(unittest.TestCase):
    def test_first_complete_joint_group_wins_not_later_fastest(self):
        rows = group(6., elapsed=20.) + group(10., elapsed=12.)
        selected = freeze.choose_first_engineering_profile(rows)
        self.assertEqual(selected["reserve_ml"], 6.)
        self.assertEqual(selected["completed_at_row_index"], 3)

    def test_failed_old_profile_is_retained_before_next_four_pass(self):
        failed = group(6., amount=40.7)[:1]
        selected = freeze.choose_first_engineering_profile(failed + group(10.))
        self.assertEqual(selected["reserve_ml"], 10.)
        self.assertEqual(selected["completed_at_row_index"], 4)
        self.assertEqual(failed[0]["result"]["received_ml"], 40.7)

    def test_infeasible_mae_precedes_spill_and_does_not_compare_time(self):
        self.assertGreater(freeze.group_score(group(amount=30., peak=0)), freeze.group_score(group(amount=39.4, peak=1)))
        self.assertEqual(freeze.group_score(group(amount=39.4, elapsed=12.)), freeze.group_score(group(amount=39.4, elapsed=20.)))
        self.assertEqual(freeze.group_score(group(elapsed=15.)), [0, 15.])

    def test_missing_duplicate_or_invalid_condition_cannot_authorize(self):
        with self.assertRaises(ValueError): freeze.choose_first_engineering_profile(group()[:3])
        rows = group();rows[2] = copy.deepcopy(rows[0])
        with self.assertRaises(ValueError): freeze.choose_first_engineering_profile(rows)
        self.assertIsNone(freeze.group_score(group(valid=False)))
        with self.assertRaises(ValueError): freeze.choose_first_engineering_profile(group(valid=False))
        wrong_order = group();wrong_order[0], wrong_order[1] = wrong_order[1], wrong_order[0]
        with self.assertRaises(ValueError): freeze.choose_first_engineering_profile(wrong_order)

    def test_same_actual_closed_band_and_joint_constraints(self):
        for amount in (39.5, 40.5): self.assertTrue(freeze.actual_case(case(199308, amount=amount))["primary_passed"])
        for kwargs in ({"amount":39.49999}, {"amount":40.50001}, {"peak":2}, {"elapsed":24.01}, {"home":False}, {"late":False}):
            self.assertFalse(freeze.actual_case(case(199308, **kwargs))["primary_passed"])
        self.assertTrue(freeze.actual_case(case(199308, elapsed=24., peak=1))["primary_passed"])

    def test_negative_baseline_evidence_is_valid_without_task_success(self):
        row = case(199308, role="baseline", peak=2, amount=40.8, home=False, late=False)
        self.assertTrue(freeze.valid_baseline_comparator(row))
        self.assertFalse(freeze.actual_case(row)["primary_passed"])
        self.assertEqual(freeze.choose_first_engineering_profile([row]+group())["reserve_ml"], 6.)

    def test_profile_exposes_actual40_fixed_angles_and_original_target(self):
        profiles = freeze.profiles_for(6., 29.)
        self.assertEqual(set(profiles), {"baseline", "candidate"})
        for retract in (27.99,31.01,True,float("nan")):
            with self.assertRaises(ValueError): freeze.profiles_for(8.,retract)
        self.assertEqual(set(profiles["candidate"]), freeze.POLICY_KEYS)
        self.assertIsNone(profiles["baseline"]["coarse_retract_tilt_deg_s"])
        self.assertEqual(profiles["baseline"]["coarse_retract_u_accel_cap"], 6.)
        self.assertEqual(profiles["baseline"]["coarse_stop_reserve_ml"], 0.)
        self.assertEqual(profiles["candidate"]["coarse_retract_tilt_deg_s"], 29.)
        self.assertEqual(profiles["candidate"]["coarse_retract_u_accel_cap"], 3.)
        for policy in profiles.values():
            self.assertEqual(policy["first_approach_tilt_deg"], 87.1)
            self.assertEqual(policy["retry_approach_tilt_deg"], 87.2)
            self.assertEqual(policy["coarse_dose_tilt_deg_s"], 24.8)
        for reserve in (-1., 12.01, True, float("nan")):
            with self.assertRaises(ValueError): freeze.profiles_for(reserve)

    def test_fresh_matrices_have_exact_four_and_twenty_cases(self):
        selection = {"profile_file":"synthetic_profiles.json", "profiles":freeze.profiles_for(6.)}
        val = freeze.make_matrix("validation", selection, "a"*64)
        test = freeze.make_matrix("test", selection, "a"*64, "b"*64)
        self.assertEqual(len(val["cases"]), 4);self.assertEqual(len(test["cases"]), 20)
        self.assertEqual({row["seed"] for row in val["cases"]}, {201101,201102})
        self.assertEqual({row["seed"] for row in test["cases"]}, set(range(201301,201311)))
        self.assertEqual(test["engineering_selection_sha256"], "a"*64)
        for row in test["cases"]:
            self.assertEqual(row["target_ml"], 40.);self.assertEqual(row["profile_key"], row["role"])
        with self.assertRaises(ValueError): freeze.make_matrix("test", selection, "a"*64)

    def test_passed_first_requires_all_three_seen_before_next_profile(self):
        first = group(8.)[:1]
        for row in first: row["local_profile_index"] = 1
        second = group(9.)
        for row in second: row["local_profile_index"] = 2
        with self.assertRaises(ValueError): freeze.validate_local_schedule(first + second)
        failed_first = group(8., amount=40.7)[:1]
        for row in failed_first: row["local_profile_index"] = 1
        freeze.validate_local_schedule(failed_first + second)
        second[0]["local_profile_index"] = True
        with self.assertRaises(ValueError): freeze.validate_local_schedule(failed_first + second)

    def test_unfrozen_draft_refuses_before_any_evidence_read_or_output(self):
        with patch.object(freeze, "PLAN_SHA256", None), patch.object(freeze, "read", side_effect=AssertionError("must not read")):
            with self.assertRaises(ValueError): freeze.freeze(Path("synthetic_not_created"), "selection")
        self.assertFalse(Path("synthetic_not_created").exists())


if __name__ == "__main__":
    unittest.main()
