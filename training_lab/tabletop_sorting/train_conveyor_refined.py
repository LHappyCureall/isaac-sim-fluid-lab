"""Fit optical features, calibrate three physical throws and compare on unseen conveyor orders."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import traceback

import numpy as np

from collect_conveyor_outlines import PARENT, PARENT_SHA, STAGES as CAMERA_STAGES, fresh_seeds
from conveyor_box_landing import EARLY, SPREAD
from conveyor_general_training import SOURCES, check_order, gate, rates, utc
from conveyor_refined_vision import fit_refined
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import default_model, setup_paths
from train_conveyor_height import collect_labels
from train_conveyor_shape_vision import STOCK_44, all_recipes
from train_conveyor_sorting import order


STAGES = ("development_a", "development_b", "validation", "test_a", "test_b", "test_c")
PROFILES = {"existing": None, "early": EARLY, "spread": SPREAD}
SOURCE_FILES = (*SOURCES, "train_conveyor_shape_vision.py", "train_conveyor_height.py",
                "collect_conveyor_outlines.py", "conveyor_outline_features.py", "conveyor_box_landing.py",
                "conveyor_refined_vision.py", Path(__file__).name)


def inputs(runs, collection):
    fingerprints = {}
    def load(folder, outline=False):
        rows = collect_labels(folder)
        names = ("labels.jsonl", "picks.jsonl")
        if outline:
            verified = {r["name"]: r for r in map(json.loads,(folder / names[0]).read_text().splitlines())}
            for row in rows:
                r = verified[row["name"]]
                if not np.isclose(row["shape"][7], (r["z"]-.118)*1000, rtol=0, atol=1e-7):
                    raise ValueError("Camera height mismatch")
                row["shape_extra_v1"] = r["shape_extra_v1"]
        for name in names:
            path = folder / name
            fingerprints[path.relative_to(runs).as_posix()] = sha(path)
        return rows
    original = [(runs/PARENT,"active"), (runs/"conveyor_continuation_20261203_200038_821429","previous")]
    history = [load(root/(split+"_"+role)) for root,role in original for split in ("train_a","train_b")]
    old_calibration = [load(root/("camera_validation_"+role)) for root,role in original]
    summary = json.loads((collection/"summary.json").read_bytes())
    if not summary["complete"] or summary["attempts"] != 264:
        raise ValueError("Unfinished real-camera collection")
    for stage in CAMERA_STAGES:
        if summary["labels"][stage]["sha256"] != sha(collection/stage/"labels.jsonl"):
            raise ValueError("Camera evidence changed since acquisition")
    measured = [load(collection / stage, True) for stage in CAMERA_STAGES]
    return history, old_calibration, measured[:4], measured[4:], fingerprints


def train(runs, base, models, collection):
    incumbent = default_model(runs,base)
    parent = runs/PARENT/"candidate.json"
    if sha(parent) != PARENT_SHA:
        raise ValueError("Frozen seven-feature parent mismatch")
    history, old_camera, fresh, camera, labels = inputs(runs, collection)
    directory = runs/("conveyor_refined_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    for file, name in ((parent,"previous"), (incumbent,"active")):
        shutil.copyfile(file,directory/(name+".json"))
    active_sha=sha(incumbent)
    seeds=fresh_seeds(runs,STAGES)
    snapshot=directory/"source_snapshot"
    snapshot.mkdir()
    for name in SOURCE_FILES:
        shutil.copyfile(Path(__file__).with_name(name),snapshot/name)
    sources={name:sha(snapshot/name) for name in SOURCE_FILES}
    write(directory/"protocol.json",dict(created_utc=utc(),seeds=seeds,sources=sources,input_hashes=labels,
          collection=collection.name, parent_sha256=PARENT_SHA, active_sha256=active_sha,
          physical_orders=18, physical_attempts=792, distinct_catalog_variants=44, motion_profiles=PROFILES,
          development="Use two new full mixed orders for each motion profile. Rank by no multiple lifts/return contact/fallback, then total strict, worst-order strict, final correct, throughput. Same trained camera across motion profiles.",
          camera_selection="Use four training feeds and two calibration feeds with additional RGB-D outline features. Keep parent if fresh camera calibration correct or worst-order count regresses. Historical feeds only provide the depth fallback.",
          evaluation="Separate validation, then three fresh independent paired full-catalog orders with matching randomized conditions. Roles: candidate, seven-feature parent, active.",
          promotion="Every candidate piece strict and all clear and >=1.03x correct/sim minute vs active on each validation and test. No regression in correct or strict vs parent. Independent raw audit required before deployment."))
    parent_data=json.loads(parent.read_bytes())
    vision,camera_scores=fit_refined(history,old_camera,parent_data["vision"],fresh,camera)
    parent_scores=[r["correct"] for r in camera_scores["fresh_calibration_parent"]]
    new_scores=[r["correct"] for r in camera_scores["selected"]["calibration"]]
    use_refined = sum(new_scores)>=sum(parent_scores) and min(new_scores)>=min(parent_scores)
    if not use_refined:
        vision=parent_data["vision"]
    write(directory/"camera_selection.json",dict(use_refined=use_refined,diagnostics=camera_scores))
    print("REFINED ROUND",directory,"camera",parent_scores,"->",new_scores,"use",use_refined,flush=True)
    for name,settings in PROFILES.items():
        model=dict(parent_data,vision=vision)
        if settings:
            model["conveyor_landing"]=settings
        write(directory/(name+".json"),model)

    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"renderer":"RayTracedLighting","extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    status=1
    try:
        from conveyor_general_stock import EXTRA_STOCK
        from conveyor_sorting_scene import ConveyorRig
        rig=ConveyorRig(app,False,extra_parts=EXTRA_STOCK)
        results={}
        def execute(stage,role):
            path=directory/(role+".json")
            folder=stage+"_"+role
            summary,_=order(rig,directory,folder,seeds[stage],44,path,recipes_fn=all_recipes)
            result=check_order(directory/folder,summary,seeds[stage],path,all_recipes,44)
            for row in map(json.loads,(directory/folder/"results.jsonl").read_text().splitlines()):
                if row["expected"]!=STOCK_44[row["name"]][0]:
                    raise ValueError("Bin reference differs from catalog")
            results.setdefault(stage,{})[role]=result

        for stage,roles in (("development_a",tuple(PROFILES)),("development_b",("spread","early","existing"))):
            for role in roles:
                execute(stage,role)
        def rank(role):
            rows=[results[stage][role]["summary"] for stage in STAGES[:2]]
            safe=all(r["multi_lifts"]==r["travel"]["contact_picks"]==r["perception"]["camera_fallbacks"]==0 for r in rows)
            return (safe,sum(r["strict"] for r in rows),min(r["strict"] for r in rows),
                    sum(r["correct"] for r in rows),sum(r["correct"] for r in rows)/sum(r["physics_s"] for r in rows))
        selected=max(PROFILES,key=rank)
        candidate=directory/"candidate.json"
        shutil.copyfile(directory/(selected+".json"),candidate)
        frozen=sha(candidate)
        write(directory/"freeze.json",dict(frozen_utc=utc(),selected=selected,use_refined=use_refined,
            parent_sha256=PARENT_SHA,candidate_sha256=frozen,active_sha256=active_sha,
            development_ranks={r:rank(r) for r in PROFILES}, camera_selection_sha256=sha(directory/"camera_selection.json")))
        print("REFINED FROZEN",selected,frozen,flush=True)
        schedule={"validation":("previous","active","candidate"),"test_a":("candidate","active","previous"),
                  "test_b":("previous","candidate","active"),"test_c":("active","previous","candidate")}
        for stage,roles in schedule.items():
            for role in roles:
                execute(stage,role)
        if (sha(candidate)!=frozen or sha(directory/"previous.json")!=PARENT_SHA or sha(parent)!=PARENT_SHA
                or sha(incumbent)!=active_sha or sha(directory/"active.json")!=active_sha
                or any(sha(Path(__file__).with_name(n))!=h or sha(snapshot/n)!=h for n,h in sources.items())
                or any(sha(runs/n)!=h for n,h in labels.items())):
            raise RuntimeError("Frozen evidence changed")
        gates={}
        for stage in schedule:
            g=gate(results[stage])
            new,old=(results[stage][r]["summary"] for r in ("candidate","previous"))
            g["parent_no_regression"]=all(new[k]>=old[k] for k in ("correct","strict"))
            gates[stage]=g
        metrics={role:rates([results[s][role] for s in STAGES[3:]]) for role in ("active","previous","candidate")}
        write(directory/"assessments.json",results)
        write(directory/"summary.json",dict(complete=True,completed_utc=utc(),attempts=792,physical_orders=18,
            test_metrics=metrics,gates=gates,eligible=all(all(g.values()) for g in gates.values()),
            candidate_sha256=frozen,parent_sha256=PARENT_SHA,active_sha256=active_sha,selected=selected))
        print("REFINED COMPLETE",gates,flush=True)
        status=0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection",type=Path,required=True)
    args=parser.parse_args()
    root,base=setup_paths()
    with exclusive(root/"conveyor_models"):
        train(root,base,root/"conveyor_models",args.collection.resolve())
