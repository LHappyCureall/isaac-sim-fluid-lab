"""Fit closing headroom in mL using completed simulator calibration cycles."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

def fit(runs):
    observed={n:[] for n in "ABC"}
    seeds=[]
    source_hashes=None
    for run in runs:
        r=json.loads((run/"result.json").read_text(encoding="utf8"))
        recorded=json.loads((run/"start.json").read_text(encoding="utf8"))["source_sha256"]
        if source_hashes is not None and recorded!=source_hashes:
            raise ValueError("Calibration runs used different simulation code")
        source_hashes=recorded
        if r["kind"]!="station_calibration" or set(r["doses"])!=set(observed):
            raise ValueError("A completed three-dose station calibration is required")
        seeds.append(r["seed"])
        if not abs(r["source_mass_kg"]*1000-36)<1e-4:
            raise ValueError("Unexpected reservoir mass")
        for name,dose in r["doses"].items():
            # Includes sample latency and the coast after the close command.
            tail=dose["coarse_ml"]-(dose["goal_ml"]-dose["lead_ml"])
            observed[name].append(tail)
    if len(set(seeds))!=len(seeds) or len(seeds)<2:
        raise ValueError("Provide independent calibration records")
    lead={n:round(max(.4,min(3.5,max(v)+.40)),3) for n,v in observed.items()}
    return {"kind":"three_cup_metering_v1","lead_ml":lead,"training_seeds":seeds,"simulation_source_sha256":source_hashes,
            "training_sha256":[hashlib.sha256((r/"result.json").read_bytes()).hexdigest() for r in runs],
            "frozen_utc":datetime.now(timezone.utc).isoformat()}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    model=fit(a.runs)
    with a.out.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(model,indent=2)+"\n")
    print(json.dumps(model))
