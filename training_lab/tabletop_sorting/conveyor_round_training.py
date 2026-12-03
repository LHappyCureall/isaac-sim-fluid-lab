"""Paired PhysX training for thin-round acquisition and tall-round delivery."""
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from clutter_stock import STOCK
from incremental_sorting import sha, write
from run_conveyor_sorting import default_model

TARGETS = ("puck_small", "barrel_large")


def focused_recipes(seed, count):
    # Two copies per SKU are available. Include both targets early and late,
    # with changing colour, axial orientation, lateral offset and actual mass.
    rng = np.random.default_rng(seed)
    n = count // 2
    if count % 2 or not 4 <= n <= 18:
        raise ValueError("Focused fixtures require 8-36 pieces in even pairs")
    round_pool = sorted(s for s in STOCK if STOCK[s][0]=="round" and s not in TARGETS)
    box_pool = sorted(s for s in STOCK if STOCK[s][0]=="box")
    rounds = [*rng.permutation(TARGETS), *rng.choice(round_pool,n-4,replace=False), *rng.permutation(TARGETS)]
    boxes = rng.choice(box_pool,n,replace=False)
    sequence = 0
    for first,second in zip(rounds,boxes):
        for sku in rng.permutation([first,second]):
            sequence += 1
            yield sequence,(str(sku),float(rng.uniform(-np.pi,np.pi)),float(rng.uniform(-.016,.016)),
                            int(rng.integers(6)),float(rng.uniform(.013,.032)))


def read(path):
    return json.loads(path.read_bytes())


def metrics(orders):
    rows = [r for o in orders for r in o["items"]]
    summaries = [o["summary"] for o in orders]
    def score(rs):
        return dict(n=len(rs), correct=sum(r["correct"] for r in rs), strict=sum(r["strict"] for r in rs),
                    lifted=sum(r["lifted_alone"] for r in rs), classified=sum(r["expected"]==r["predicted"] for r in rs))
    total = score(rows)
    seconds = sum(r["physics_s"] for r in summaries)
    return dict(**total, throughput=total["correct"]*60/seconds, physics_s=seconds,
                wall_s=sum(r["wall_s"] for r in summaries), wrong=sum(r["wrong"] for r in summaries),
                multi=sum(r["multi_lifts"] for r in summaries),
                return_contact=sum(r["travel"]["contact_picks"] for r in summaries),
                fallbacks=sum(r["perception"]["camera_fallbacks"] for r in summaries),
                targets={name:score([r for r in rows if r["name"]==name]) for name in TARGETS})


def rank(result):
    tar = list(result["targets"].values())
    return (not (result["wrong"] or result["multi"] or result["return_contact"] or result["fallbacks"]),
            min(t["strict"] for t in tar),sum(t["strict"] for t in tar),result["strict"],result["correct"],
            result["throughput"])


def decide(scores):
    candidate, short, active = (scores[k] for k in ("candidate","short","active"))
    safe = all(candidate[k]==0 for k in ("multi","return_contact","fallbacks","wrong"))
    keep_total = all(candidate[k]>=p[k] for p in (short,active) for k in ("strict","correct","lifted","classified"))
    keep_targets = all(candidate["targets"][n][k] >= p["targets"][n][k]
                       for p in (short,active) for n in TARGETS for k in ("correct","strict","lifted"))
    gains = any(candidate["targets"][n][k]>short["targets"][n][k] for n in TARGETS for k in ("strict","correct","lifted"))
    perfect = all(t["strict"]==t["n"] and t["n"]>0 for t in candidate["targets"].values())
    speed = candidate["throughput"]>=.97*short["throughput"] and candidate["throughput"]>=1.03*active["throughput"]
    return dict(clear=safe,overall_retained=keep_total,targets_retained=keep_targets,
                targets_gain_or_ceiling=gains or perfect,fast=speed)


def train_round_items(rig,runs,models,base,count,seed,order):
    incumbent = default_model(runs,base)
    parent = read(incumbent)
    if "conveyor_return" in parent:
        near = parent["conveyor_return"]
    else:
        paths = sorted(runs.glob("conveyor_return_*/candidate.json"),reverse=True)
        source = next((p for p in paths if (p.parent/"summary.json").is_file()
                       and read(p.parent/"baseline.json").get("conveyor_pick")==parent.get("conveyor_pick")),None)
        if source is None:
            raise RuntimeError("Run --return-path against your current grasp profile first.")
        near = read(source)["conveyor_return"]
    # Separate mixed and enriched orders. A new fixture resets the station and bins.
    sizes = dict(dev_short=8,dev_loaded=28,val_short=8,val_loaded=28,
                 test_short_a=8,test_short_b=8,test_short_c=8,test_loaded=28,test_mixed=count)
    seeds = {key:seed+i for i,key in enumerate(sizes)}
    used = set()
    for path in runs.glob("conveyor_*/protocol.json"):
        old = read(path).get("seeds",{})
        used.update(old.values() if isinstance(old,dict) else old)
    if used.intersection(seeds.values()):
        raise ValueError("Order seed already used; omit --seed for fresh orders.")
    dest = runs/("conveyor_round_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    dest.mkdir()
    shutil.copyfile(incumbent,dest/"active.json")
    short = dict(parent,conveyor_return=near)
    write(dest/"short.json",short)
    settings = {"raised":dict(thin_lift_mm=3.5,thin_close_s=.38,tall_throw_z_m=.269,
                              tall_lane_scale=.80,tall_release_y_m=.046),
                "high":dict(thin_lift_mm=6.,thin_close_s=.42,tall_throw_z_m=.255,
                            tall_lane_scale=.70,tall_release_y_m=.052)}
    sources = {n:sha(Path(__file__).with_name(n)) for n in ("conveyor_round_training.py","train_conveyor_sorting.py",
               "run_conveyor_sorting.py","sort_scene.py","conveyor_sorting_scene.py","clutter_vision.py","clutter_stock.py")}
    write(dest/"protocol.json",dict(seeds=seeds,sizes=sizes,profiles=settings,parent_sha=sha(incumbent),
          short_sha=sha(dest/"short.json"),sources=sources,
          selection="Training only: safety, smaller of two target strict counts, sum target strict, all strict, correct, throughput.",
          gate="Validation and test separately: preserve correct/strict/lifted per target and total vs both controls, and total classified. Improve target success vs short or both targets all strict. Zero wrong/multi/return contact/fallback, >=97% short throughput and >=103% active. On normal mixed order preserve correct/strict vs active."))
    for name,config in settings.items():
        candidate = dict(short, round_handling=config)
        if short.get("conveyor_delivery"):
            candidate["conveyor_delivery"] = dict(short["conveyor_delivery"],
                thin_round_z_offset_m=config["thin_lift_mm"] / 1000,
                thin_round_close_s=config["thin_close_s"])
        write(dest/(name+".json"),candidate)
    print("ROUND ITEMS",dest,flush=True)
    all_orders = {}
    def execute(case,roles):
        group = {}
        for role in roles:
            folder = case+"_"+role
            summary,_ = order(rig,dest,folder,seeds[case],sizes[case],dest/(role+".json"),focused=case!="test_mixed")
            rows = [json.loads(line) for line in (dest/folder/"results.jsonl").read_text().splitlines()]
            if not summary["finished"] or summary["admitted"]!=sizes[case] or sorted(r["source_sequence"] for r in rows)!=list(range(1,sizes[case]+1)):
                raise RuntimeError("Incomplete stream: "+folder)
            if case!="test_mixed" and any(sum(r["name"]==n for r in rows)!=2 for n in TARGETS):
                raise RuntimeError("Target exposure differs from the fixture: "+folder)
            group[role] = dict(summary=summary,items=rows)
        if len({g["summary"]["supply_sha256"] for g in group.values()})!=1:
            raise RuntimeError("Physical infeed differs in "+case)
        all_orders[case] = group
    dev = ("dev_short","dev_loaded")
    for case in dev:
        execute(case,("short",*settings))
    def aggregate(cases,roles):
        return {role:metrics([all_orders[c][role] for c in cases]) for role in roles}
    development = aggregate(dev,("short",*settings))
    selected = max(settings,key=lambda k:rank(development[k]))
    candidate = dest/"candidate.json"
    shutil.copyfile(dest/(selected+".json"),candidate)
    frozen = sha(candidate)
    write(dest/"freeze.json",dict(selected=selected,candidate_sha=frozen,development=development))
    roles = ("active","short","candidate")
    val = ("val_short","val_loaded")
    tests = tuple(c for c in sizes if c.startswith("test_"))
    for i,case in enumerate((*val,*tests)):
        execute(case,roles[i%3:]+roles[:i%3])
    scores = {split:aggregate(cases,roles) for split,cases in (("validation",val),("test",tests),("mixed",("test_mixed",)))}
    gates = {split:decide(scores[split]) for split in ("validation","test")}
    mixed = scores["mixed"]
    gates["mixed"] = {"retained":all(mixed["candidate"][k]>=mixed["active"][k] for k in ("strict","correct"))}
    promote = all(all(flags.values()) for flags in gates.values())
    if sha(default_model(runs,base)) != sha(dest/"active.json") or sha(candidate)!=frozen:
        raise RuntimeError("Checkpoint changed during paired runs")
    if promote:
        pending = models/"current.tmp"
        shutil.copyfile(candidate,pending)
        pending.replace(models/"current.json")
    write(dest/"summary.json",dict(promoted=promote,gates=gates,selected=selected,metrics=scores,
          candidate_sha=frozen,active_sha=sha(default_model(runs,base)),
          paired={c:{r:x["summary"]["supply_sha256"] for r,x in g.items()} for c,g in all_orders.items()}))
    print("ROUND ITEMS COMPLETE",dest,gates,"promoted",promote,flush=True)
