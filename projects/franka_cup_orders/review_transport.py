"""Summarize Isaac Sim transport runs and independently recompute the carry and place gates."""
import argparse
import hashlib
import json
import math
from pathlib import Path

SLOTS = {"A": (.365, .155), "B": (.465, .155), "C": (.565, .155)}
PHASES = ["over_pick", "descend", "grasp", "lift", "carry_to_slot", "lower", "release", "retreat", "settle"]


def in_slot(name, sample):
    return (math.dist(sample["xyz_m"][:2], SLOTS[name]) <= .008
            and abs(sample["xyz_m"][2] - .104) <= .004 and sample["tilt_deg"] <= 5
            and sample["speed_m_s"] <= .015 and max(sample["finger_n"]) < .02)


def review(folder):
    result = json.loads((folder / "result.json").read_text("utf8"))
    rows = [json.loads(s) for s in (folder / "trace.jsonl").read_text("utf8").splitlines()]
    assert result["kind"] == "three_empty_cup_transport_v1"
    assert sorted(result["sequence"]) == sorted(result["layout"]) == list("ABC")
    assert result["steps"] / 120 == result["physics_s"]
    assert all(0 < b["step"] - a["step"] <= 6 for a, b in zip(rows, rows[1:]))
    performed = [(r["cup"], r["phase"]) for i, r in enumerate(rows)
                 if not i or (r["cup"], r["phase"]) != (rows[i-1]["cup"], rows[i-1]["phase"])]
    scan_ok = sorted(result["camera_layout"]) == list("ABC")
    expected = [(n, p) for n in result["sequence"] for p in PHASES] if scan_ok else []
    assert performed == expected
    if rows:
        assert rows[-1]["step"] == result["steps"]
    assert set(result["cups"]) == ({*SLOTS} if scan_ok else set())
    for name, m in result["cups"].items():
        carry = [s for s in rows if s["cup"] == name and s["phase"] == "carry_to_slot"]
        settle = [s for s in rows if s["cup"] == name and s["phase"] == "settle"]
        assert carry and settle
        min_lift_mm = min((s["xyz_m"][2] - .1) * 1000 for s in carry)
        bilateral = sum(min(s["finger_n"]) > .02 for s in carry) / len(carry)
        assert math.isclose(m["min_carry_lift_mm"], min_lift_mm)
        assert math.isclose(m["bilateral_fraction"], bilateral)
        assert m["carry_ok"] == (min_lift_mm >= 50 and bilateral >= .8)
        assert m["stable_after_release"] == all(in_slot(name, s) for s in settle)
        final = result["final"][name]
        assert math.isclose(m["final_slot_error_mm"], 1000 * math.dist(final["xyz_m"][:2], SLOTS[name]))
        assert m["final_slot_ok"] == in_slot(name, final)
    passed = (result["camera_layout"] == result["layout"] and set(result["cups"]) == set(SLOTS)
              and not result["particle_systems"] and not result["dispenser_prims"]
              and all(m["carry_ok"] and m["stable_after_release"] and m["final_slot_ok"]
                      for m in result["cups"].values()))
    assert result["passed"] == passed
    keys = ["seed", "layout", "sequence", "camera_layout", "cups", "passed", "steps", "physics_s",
            "wall_s", "completed_utc", "particle_systems", "dispenser_prims", "source_sha256"]
    entry = {k: result[k] for k in keys}
    entry["trace_sha256"] = hashlib.sha256((folder / "trace.jsonl").read_bytes()).hexdigest()
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    orders = [review(f) for f in args.folders]
    assert len({o["seed"] for o in orders}) == len(orders)
    assert all(o["source_sha256"] == orders[0]["source_sha256"] for o in orders)
    with args.out.open("x", encoding="utf8", newline="\n") as out:
        json.dump({"kind": "three_empty_cup_transport_v1", "orders": orders,
                   "passed": sum(o["passed"] for o in orders), "total": len(orders)}, out, indent=2)
        out.write("\n")
