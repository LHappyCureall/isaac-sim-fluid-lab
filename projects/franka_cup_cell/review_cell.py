"""Read a completed study and recompute its grip and dispensing checks from the traces."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def inspect(path):
    result=json.loads((path/"result.json").read_text())
    rows=[json.loads(line) for line in (path/"trace.jsonl").read_text().splitlines()]
    assert all(0<b["step"]-a["step"]<=6 for a,b in zip(rows,rows[1:]))
    assert rows[-1]["step"] * result["step_s"] == result["physical_s"] or math.isclose(
        rows[-1]["step"] * result["step_s"],result["physical_s"],abs_tol=.0005)
    for r in rows:
        values=[*r["cup"],r["speed_m_s"],r["tilt_deg"],*r["finger_normal_N"]]
        assert all(math.isfinite(x) for x in values)
        assert 0<=r["in_cup"]+r["in_supply"]<=375 and 0<=r["below_or_on_table"]<=375
    station=next(r for r in reversed(rows) if r["phase"]=="park_arm")
    full=next((r for r in reversed(rows) if r["phase"]=="undock_dispenser"),None)
    end=rows[-1]
    water=result["water_mass_kg"]*1000
    assert math.isclose(water,10.,abs_tol=.0001) and rows[0]["in_supply"]==375
    def grip(phase):
        obs=[r for r in rows if r["phase"]==phase]
        return bool(obs and min(r["cup"][2] for r in obs)>=.15 and
                    mean(min(r["finger_normal_N"])>.02 for r in obs)>=.8)
    settled=[r for r in rows if r["phase"]=="settle_tray"]
    tests=dict(empty_pick=grip("carry_empty"),full_pick=grip("carry_full"),
               station_release=bool(station["in_cup"]==0 and station["in_supply"]==375 and max(station["finger_normal_N"])<.02
                   and math.dist(station["cup"][:2],(.515,0.))<.008 and abs(station["cup"][2]-.1)<.004
                   and station["tilt_deg"]<6 and station["speed_m_s"]<.02),
               fill=bool(full and full["in_cup"]*10/375>=9.5),
               tray=bool(settled and math.dist(end["cup"][:2],(.425,.155))<=.008 and
                   all(max(r["finger_normal_N"])<.02 and abs(r["cup"][2]-.104)<=.004 and r["tilt_deg"]<=5
                       and r["speed_m_s"]<=.015 for r in settled)),
               retained=(end["in_cup"]>=374 and max(r["below_or_on_table"] for r in rows)<=1))
    assert tests==result["gates"] and all(tests.values())==result["passed"]
    assert math.isclose(end["in_cup"]*10/375,result["final_ml"])
    return {k:result[k] for k in ("seed","command_per_finger_mm","passed","station_ml","final_ml","tray_xy_error_mm",
            "physical_s","wall_s","final_outside_particles","max_sampled_spill_particles","gates")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    protocol=json.loads((args.run/"protocol.json").read_text())
    summary=json.loads((args.run/"summary.json").read_text())
    train,test=protocol["train"],protocol["test"]
    jaws=protocol["command_per_finger_mm"]
    assert len(set(train+test))==len(train)+len(test)
    cal=[inspect(args.run/f"train_{seed}_{int(j)}") for seed in train for j in jaws]
    checked=[inspect(args.run/f"test_{seed}") for seed in test]
    for original,rec in zip(summary["training"]+summary["test"],cal+checked,strict=True):
        assert all(original[k]==v for k,v in rec.items())
    rank=min(summary["ranking"],key=lambda r:(-r["passes"], r["mean_finger_N"] if r["mean_finger_N"] is not None else math.inf))
    digest=hashlib.sha256((args.run/"policy.json").read_bytes()).hexdigest()
    assert summary["policy_sha256"]==digest and all(r["command_per_finger_mm"]==rank["jaw_mm"] for r in checked)
    output=dict(task="narrow SDK mug, gravity fill station, tray placement",date="2026-12-01",
                calibration=summary["ranking"],selected_jaw_mm=rank["jaw_mm"],policy_sha256=digest,
                count_train=len(cal),count_test=len(checked),test_passes=sum(r["passed"] for r in checked),test=checked)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(output,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(output,allow_nan=False))
