from pathlib import Path
import argparse
import gzip
import hashlib
import json
import math
import statistics as st

CASES = {
    "rack_minus6": "engineering_rack_04", "rack_0": "rack_1", "rack_plus6": "rack_2",
    "scan_level": "spring_surface_0", "scan_up": "surface_1", "scan_down": "surface_2",
    "rigid_timed": "engineering_surface_04", "rigid_wait": "rigid_wait_control",
    **{f"edge_raw_{i}": f"edge_{i}" for i in range(3)},
    **{f"edge_fresh_{i}": f"edge_new_{i}" for i in range(3)},
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-6):
        raise ValueError(f"Inconsistent readback {a} vs {b}")

def review(root, calibration):
    results = {}
    for name, original in CASES.items():
        folder = root / name if (root / name).is_dir() else root / original
        with gzip.open(folder / "trace.jsonl.gz", "rt", encoding="utf8") as f:
            rows = [json.loads(line) for line in f]
        result = json.loads((folder / "result.json").read_text("utf8"))
        m = result["metrics"]
        assert len(rows) == result["steps"]
        close(result["sim_s"], len(rows) / 240)
        for index, row in enumerate(rows, 1):
            assert row["step"] == index
            numbers = row["tcp"] + row.get("object_pose", []) + row.get("object_velocity", []) + [row.get("normal_n", 0)]
            assert all(map(math.isfinite, numbers))
        if result["task"] == "rack":
            end = rows[-1]["object_pose"]
            error = 1000 * math.dist(end[:2], [.47,.105])
            lift = 1000 * (min(r["object_pose"][2] for r in rows if r["phase"]=="carry") - .122)
            rest = 1000 * max(math.hypot(*r["object_velocity"][:3]) for r in rows[-72:])
            retract = 1000 * (rows[-1]["tcp"][2] - end[2])
            close(error, m["release_xy_error_mm"])
            close(lift, m["carry_min_lift_mm"])
            close(rest, m["rest_max_speed_mm_s"])
            close(retract, m["retreated_mm"])
            passed = lift >= 70 and m["min_side_clearance_mm"] > 0 and abs(end[2]-.122)<.002 and rest<5 and retract>70
        elif result["task"] == "surface":
            scan = [r for r in rows if r["phase"]=="scan"]
            forces = [r["normal_n"] for r in scan]
            close(st.mean(forces), m["mean_force_n"])
            close(sum(2<=v<=4 for v in forces)/len(forces), m["within_2_to_4_n"])
            close(max(r["normal_n"] for r in rows if r["phase"]!="retreat"), m["peak_force_n"])
            close(1000*(scan[-1]["tcp"][0]-scan[0]["tcp"][0]), m["measured_scan_mm"])
            passed = (name=="rigid_timed" or m.get("contact_confirmed_before_scan")) and m["within_2_to_4_n"]>=.9 and m["peak_force_n"]<=8 and m["measured_scan_mm"]>=75
        else:
            low = 0
            for row in rows:
                if row["phase"]!="search":
                    continue
                low = low+1 if row["normal_n"]<.8 else 0
                if low==5:
                    break
            assert low==5
            x = row["tcp"][0]*1000
            close(x, m["detected_x_mm"])
            offset = calibration["offset_mm"] if name.startswith("edge_fresh") else 0
            close(abs(x-offset-m["true_edge_x_mm"]), m["absolute_error_mm"])
            close(max(r["normal_n"] for r in rows), m["peak_force_n"])
            passed = m["contact_confirmed"] and m["absolute_error_mm"]<=5 and m["peak_force_n"]<=8 and m["retreat_height_mm"]>=30 and rows[-1]["normal_n"]<.1
        assert bool(passed)==result["passed"], name
        results[name] = {"result":result,"result_sha256":sha(folder/"result.json"),"trace_sha256":sha(folder/"trace.jsonl.gz")}
    assert results["edge_raw_0"]["result_sha256"]==calibration["source_result_sha256"]
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("records",type=Path)
    p.add_argument("--calibration",type=Path,default=Path(__file__).with_name("edge_calibration.json"))
    p.add_argument("--write",type=Path)
    args=p.parse_args()
    results=review(args.records,json.loads(args.calibration.read_text("utf8")))
    if args.write:
        args.write.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n","utf8")
    for name,r in results.items():
        print(name, "PASS" if r["result"]["passed"] else "FAIL", r["result"]["steps"])
