"""Rerun the preceding refined checkpoint on a completed run's four frozen feeds."""
import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path


PRIOR = "conveyor_refined_20261203_214033_682636"
PRIOR_SHA = "8853670ae1d9a45c18a74ee09b00b38c20816e98e4b61f08a85c1100783cebfa"
STAGES = ("validation", "test_a", "test_b", "test_c")
N = 44
FPS = 120


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect_order(folder, stage, model, seed):
    from train_conveyor_shape_vision import STOCK_44, all_recipes
    from conveyor_general_training import check_order
    summary = read(folder / "summary.json")
    assessed = check_order(folder, summary, seed, model, all_recipes, N)
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_bytes().splitlines()]
    rows.sort(key=lambda r: r["piece"])
    require([r["piece"] for r in rows] == list(range(1, N+1)), f"Incomplete physical picks: {folder}")
    prev = 0
    pieces = {}
    for r in rows:
        seq, end = r["source_sequence"], r["completion_tick"]
        require(STOCK_44[r["name"]][0] == r["expected"] and end > prev, f"Physical ledger: {folder}")
        pieces[seq] = dict(name=r["name"], seq=seq, correct=r["correct"], strict=r["strict"],
                           cycle_s=(end-prev)/FPS)
        prev = end
    require(abs(prev/FPS-summary["physics_s"]) <= .00051, f"Incomplete order cycle: {folder}")
    return dict(stage=stage, summary=summary, by_seq=pieces, failures=assessed["failures"])


def freeze(run, project, allow_old=False):
    from train_conveyor_refined import SOURCE_FILES
    prior = run.parent / PRIOR
    require(run.name.startswith("conveyor_refined_") and (allow_old or run != prior),
            "Supply the newly completed primary experiment, not the historical run")
    prior_model, new_model = prior/"candidate.json", run/"candidate.json"
    protocol, completed, frozen = (read(run/n) for n in ("protocol.json","summary.json","freeze.json"))
    require(completed["complete"] and completed["attempts"] == 792 and completed["physical_orders"] == 18,
            "Primary training must finish first")
    require(N == protocol["distinct_catalog_variants"] and digest(prior_model) ==
            read(prior/"freeze.json")["candidate_sha256"] == PRIOR_SHA, "Prior checkpoint mismatch")
    require(frozen["candidate_sha256"] == completed["candidate_sha256"] == digest(new_model),
            "Current checkpoint differs from the training freeze")
    require(set(SOURCE_FILES) == set(protocol["sources"]), "Primary runtime source names changed")
    for name, expected in protocol["sources"].items():
        require(Path(name).name == name and digest(project/name) == digest(run/"source_snapshot"/name) == expected,
                f"Frozen implementation changed: {name}")
    old_seeds = set(read(prior/"protocol.json")["seeds"].values())
    seeds = {s:protocol["seeds"][s] for s in STAGES}
    require(len(set(seeds.values())) == 4 and (allow_old or not old_seeds.intersection(seeds.values())),
            "New and historical holdouts overlap")
    reference = {s:inspect_order(run/(s+"_candidate"),s,new_model,seeds[s]) for s in STAGES}
    evidence = {n:digest(run/n) for n in ["protocol.json","summary.json","freeze.json","candidate.json"]}
    for s in STAGES:
        for filename in ("summary.json", "results.jsonl", "picks.jsonl"):
            relative = s+"_candidate/"+filename
            evidence[relative] = digest(run/relative)
    return prior_model, seeds, reference, evidence


def compare(current, previous):
    s = current["summary"]
    t = previous["summary"]
    require(s["supply_sha256"] == t["supply_sha256"] and s["seed"] == t["seed"], "Unpaired feed")
    pairs = []
    for seq in sorted(current["by_seq"]):
        a, b = current["by_seq"][seq], previous["by_seq"][seq]
        require(a["name"] == b["name"], "Mismatched piece at same feed position")
        pairs.append(dict(seq=seq,name=a["name"],new_correct=a["correct"],prior_correct=b["correct"],
                          new_strict=a["strict"],prior_strict=b["strict"],new_cycle_s=a["cycle_s"],
                          prior_cycle_s=b["cycle_s"]))
    return pairs


def totals(orders):
    from conveyor_general_training import rates
    values = rates(orders)
    values["mean_cycle_s"] = values["physics_s"] / values["pieces"]
    return values


def execute(run, project, prior_model, seeds, reference, evidence, dest):
    from incremental_sorting import write
    from train_conveyor_shape_vision import all_recipes
    from train_conveyor_sorting import order
    # A single immutable output name per primary run prevents accidental repeats.
    dest.mkdir(exist_ok=False)
    write(dest/"protocol.json", dict(primary=run.name, preceding=PRIOR, preceding_sha256=PRIOR_SHA,
          primary_files=evidence,comparison_runner_sha256=digest(Path(__file__)),created_utc=utc(),
          stages=STAGES, seeds=seeds, additional_orders=4, additional_physical_attempts=176,
          purpose="Paired evaluation of last round's frozen candidate; no fitting, selection, or default updates.",
          timing="Order cycle in simulation seconds per attempted part includes initial infeed wait. "
                 "Per-piece cycle is elapsed time since the previous pick finished, starting at order reset."))
    from isaacsim import SimulationApp
    app=SimulationApp({"headless": True, "renderer": "RayTracedLighting", "extra_args": [
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    status=1
    try:
        from conveyor_general_stock import EXTRA_STOCK
        from conveyor_sorting_scene import ConveyorRig
        from cup_scene import DT
        require(abs(DT-1/FPS)<1.e-12, "Physics timestep changed")
        rig=ConveyorRig(app,False,extra_parts=EXTRA_STOCK)
        previous, results = {}, {}
        for stage in STAGES:
            order(rig,dest,stage,seeds[stage],N,prior_model,recipes_fn=all_recipes)
            previous[stage]=inspect_order(dest/stage,stage,prior_model,seeds[stage])
            pairs=compare(reference[stage],previous[stage])
            write(dest/stage/"paired.json",pairs)
            results[stage]=dict(current=totals([reference[stage]]),prior_refined=totals([previous[stage]]),
                strict_gained=sum(p["new_strict"] and not p["prior_strict"] for p in pairs),
                strict_lost=sum(p["prior_strict"] and not p["new_strict"] for p in pairs),
                feed_sha256=previous[stage]["summary"]["supply_sha256"],seed=seeds[stage],
                result_sha256=digest(dest/stage/"results.jsonl"),order_summary_sha256=digest(dest/stage/"summary.json"),
                picks_sha256=digest(dest/stage/"picks.jsonl"),paired_sha256=digest(dest/stage/"paired.json"))
            with (dest/"completed_orders.jsonl").open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(dict(stage=stage,completed_utc=utc(),**results[stage]))+"\n")
            print("PAIRED",stage,results[stage]["current"]["strict"],results[stage]["prior_refined"]["strict"],flush=True)
        require(freeze(run,project)[3] == evidence, "Primary evidence changed during comparison")
        combined = {role:totals([group[s] for s in STAGES[1:]])
                    for role,group in (("current",reference),("prior_refined",previous))}
        write(dest/"summary.json",dict(complete=True,completed_utc=utc(),additional_attempts=176,
              orders=results,held_out_3_orders=combined,prior_refined_sha256=PRIOR_SHA,
              current_sha256=evidence["candidate.json"],protocol_sha256=digest(dest/"protocol.json")))
        status=0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",required=True,type=Path)
    parser.add_argument("--check-only",action="store_true",help="Check primary evidence without running physics")
    args=parser.parse_args()
    run=args.evaluation.resolve()
    project=run.parents[2]/"tabletop_sorting"
    sys.path.insert(0,str(project))
    from run_conveyor_sorting import setup_paths
    runs, _=setup_paths()
    require(run.parent == runs.resolve(),"Use the primary workspace run under training_lab/runs/tabletop_sorting")
    prior_model,seeds,reference,evidence=freeze(run,project,allow_old=args.check_only and run.name==PRIOR)
    dest=runs/("prior_refined_comparison_"+run.name.removeprefix("conveyor_refined_"))
    print("PAIRED OUTPUT",dest,flush=True)
    if args.check_only:
        print("Verified four complete ledgers, matched source snapshots and two frozen checkpoints.")
        return 0
    from incremental_sorting import exclusive
    with exclusive(runs/"conveyor_models"):
        return execute(run,project,prior_model,seeds,reference,evidence,dest)


if __name__=="__main__":
    sys.exit(main())
