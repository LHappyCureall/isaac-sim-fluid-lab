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
        self.assertEqual(runs["P31"]["scored_by_batch"], [60] * 16 + [40])
        self.assertEqual(runs["P31"]["n_per_arm"], 1000)
        self.assertEqual({k: v["strict"] for k, v in runs["P31"]["arms"].items()},
                         {"P24": 977, "P30": 978, "P31": 966})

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
