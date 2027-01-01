"""CPU-only checks for the reviewed archive and the private-to-public projection."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest import mock

import h1_bowls_bundle as bundle


class BowlArchiveTests(unittest.TestCase):
    def test_release_without_workspace(self):
        root = Path(__file__).resolve().parents[1]
        bundle.check(root)
        data = json.loads((root / bundle.RESULTS).read_bytes())
        runs = {r["version"]: r for r in data["runs"]}
        self.assertEqual(len(runs), len(bundle.RUNS))
        self.assertEqual(runs["P4"]["candidate_setting"], "per_order_selector")
        self.assertEqual(runs["P4"]["arms"]["P4"]["strict_by_batch"], [56, 57, 54])
        self.assertEqual(runs["P6a"]["arms"]["P5"]["strict"], 115)
        self.assertEqual(runs["P6b"]["arms"]["P5"]["strict"], 114)
        self.assertEqual(runs["P10"]["n_per_arm"], 120)
        self.assertEqual(runs["P10"]["repeat_same_inputs"]["P10"]["strict"], 119)
        self.assertEqual(runs["P24"]["arms"]["P24"]["strict_by_batch"], [60, 59, 60, 60, 59])
        self.assertEqual(runs["P24"]["arms"]["P24"]["stable"], 300)
        self.assertEqual(runs["P30"]["arms"]["short"]["strict"], 296)
        self.assertEqual(runs["P30"]["arms"]["P30"]["strict"], 298)
        expected = {
            "P31": {"P24": 977, "P30": 978, "P31": 966},
            "P32": {"P30": 975, "P31": 983, "P32": 987},
            "P33": {"P30": 983, "P32": 978, "P33": 978},
            "P34": {"P32": 977, "P33": 973, "P34": 973},
            "P35": {"P32": 975, "P34": 976, "P35": 974},
            "P36": {"P32": 972, "P35": 982, "P36": 964},
        }
        for tag, totals in expected.items():
            with self.subTest(tag=tag):
                self.assertEqual(runs[tag]["scored_by_batch"], [60] * 16 + [40])
                self.assertEqual(runs[tag]["n_per_arm"], 1000)
                self.assertEqual({k: v["strict"] for k, v in runs[tag]["arms"].items()}, totals)

    def test_paired_trials_require_matching_inputs_and_exchanges(self):
        pair = dict(n=40, padded=20, arm_inputs_sha256=dict.fromkeys(("p32", "p35", "candidate"), "same"),
                    failed={"p32": [3], "p35": [4], "candidate": [3]},
                    pairs={"p32": dict(rescued=[], regressed=[]), "p35": dict(rescued=[4], regressed=[3])})
        bundle.verify_pairing("P36", pair, 40)
        with self.assertRaises(ValueError):
            bundle.verify_pairing("P35", pair, 40)
        with self.assertRaises(ValueError):
            bundle.verify_pairing("P36", pair, 60)
        with mock.patch.dict(pair["arm_inputs_sha256"], candidate="different"), self.assertRaises(ValueError):
            bundle.verify_pairing("P36", pair, 40)
        pair["pairs"]["p35"]["rescued"] = [3]
        with self.assertRaises(ValueError):
            bundle.verify_pairing("P36", pair, 40)

    def test_last_batch_checks_all_flags_but_scores_only_the_prefix(self):
        stations = [{"station": i, "stable_slot": i not in (10, 56)} for i in range(60)]
        raw = json.dumps({"seed": 17, "stations": stations}).encode()
        result = dict(strict_pass=[s["stable_slot"] for s in stations], strict=58, stable_slot=58,
                      result_sha256=hashlib.sha256(raw).hexdigest())
        pair = dict(seed=17, failed={"candidate": [10]}, candidate=dict(strict=39, stable=39))
        with mock.patch.object(Path, "read_bytes", return_value=raw):
            bundle.verify_scores(Path("."), result, pair, "candidate", 40)
            pair["candidate"]["stable"] = 38
            with self.assertRaises(ValueError):
                bundle.verify_scores(Path("."), result, pair, "candidate", 40)
            pair["candidate"]["stable"] = 39
            result["strict_pass"][56] = True
            with self.assertRaises(ValueError):
                bundle.verify_scores(Path("."), result, pair, "candidate", 40)

    def test_projection_and_inconsistent_input(self):
        arm = dict(n=60, strict=59, stable=60, thumb_over=1, slip=0, fell=0, debug="PRIVATE")
        pair = {"p23": arm, "candidate": arm, "notes": "PRIVATE"}
        totals = {k: arm[k] * 5 for k in ("n", *bundle.COUNTS)}
        source = {"splits": dict.fromkeys(bundle.FRESH, pair), "unseen_conditions": 300,
                  "totals": {"p23": totals, "candidate": totals}, "trace": "PRIVATE"}
        with mock.patch.object(Path, "read_bytes", return_value=json.dumps(pair).encode()):
            result = bundle.aggregate("P24", source, Path("."))
            self.assertNotIn("PRIVATE", json.dumps(result))
            self.assertEqual(result["arms"]["P24"]["strict"], 295)
            totals["strict"] += 1
            with self.assertRaises(ValueError):
                bundle.aggregate("P24", source, Path("."))
            del source["splits"]["fresh_05"]
            with self.assertRaises(ValueError):
                bundle.aggregate("P24", source, Path("."))

    def test_unreviewed_changes_rejected(self):
        with self.assertRaises(ValueError):
            bundle.pinned(b"edits", bundle.GUIDE_SHA, bundle.GUIDE)
        for bad in (-1, 61, True, 59.5, "60"):
            with self.assertRaises(ValueError):
                bundle.count(bad, 60)


if __name__ == "__main__":
    unittest.main()
