"""Calibrate conveyor pickup and release on physical orders; promote on fresh paired feeds."""
from datetime import datetime
import json
from pathlib import Path
import shutil

from incremental_sorting import sha, write
from run_conveyor_sorting import default_model


def rates(rows):
    count = sum(row["pieces"] for row in rows)
    seconds = sum(row["physics_s"] for row in rows)
    wall = sum(row["wall_s"] for row in rows)
    streams = [row["perception"] for row in rows]
    frames = sum(item["frames"] for item in streams)
    correct = sum(row["correct"] for row in rows)
    return dict(pieces=count, correct=correct, strict=sum(r["strict"] for r in rows),
                classified=sum(r["classified"] for r in rows), single_lifts=sum(r["single_lifts"] for r in rows),
                wrong=sum(r["wrong"] for r in rows), multi_lifts=sum(r["multi_lifts"] for r in rows),
                physics_s=seconds, wall_s=wall, correct_per_sim_min=60*correct/seconds,
                correct_per_wall_min=60*correct/wall, camera_frames=frames,
                feature_ms_frame=1000*sum(s["feature_s"] for s in streams)/frames if frames else None,
                recognition_ms_piece=1000*sum(s["camera_s"]+s["feature_s"]+s["inference_s"]
                                               for s in streams)/count,
                wait_sim_s_piece=sum(s["wait_sim_s"] for s in streams)/count)


def decision(pairs, return_only=False):
    for pair in pairs:
        a, b = pair["baseline"], pair["candidate"]
        if a["seed"] != b["seed"] or a["supply_sha256"] != b["supply_sha256"]:
            return False
        if not all(r["finished"] and r["admitted"] == r["pieces"] == r["requested"] for r in (a,b)):
            return False
        if any(b[k] < a[k] for k in ("correct","strict","classified","single_lifts")):
            return False
        if any(b[k] > a[k] for k in ("wrong","multi_lifts")):
            return False
        if return_only:
            trip = b["travel"]
            if (b["detected"] != b["requested"] or trip["observed"] != b["requested"]
                    or b["perception"]["camera_fallbacks"] or trip["contact_picks"]
                    or trip["max_idle_error_m"] > .015
                    or b["correct_per_sim_min"] < 1.03*a["correct_per_sim_min"]):
                return False
    if return_only:
        return True
    a,b = (rates([p[k] for p in pairs]) for k in ("baseline","candidate"))
    return ((b["strict"] > a["strict"] or b["correct"] > a["correct"])
            and b["correct_per_sim_min"] > a["correct_per_sim_min"]
            and b["recognition_ms_piece"] < a["recognition_ms_piece"])


def calibrate(rig, runs, models, base, count, seed, order, *, return_only=False):
    roles = ("calibration", "validation", "test_a", "test_b")
    seeds = {name: seed+i for i,name in enumerate(roles)}
    used = set()
    for pattern in ("conveyor_efficiency_*/protocol.json","conveyor_train_*/protocol.json","conveyor_return_*/protocol.json","conveyor_round_*/protocol.json","conveyor_general_*/protocol.json"):
        for path in runs.glob(pattern):
            used.update(json.loads(path.read_text())["seeds"].values())
    if used.intersection(seeds.values()):
        raise ValueError("Reused comparison seeds. Omit --seed for new orders.")
    prefix = "conveyor_return_" if return_only else "conveyor_efficiency_"
    directory = runs / (prefix+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    baseline = directory/"baseline.json"
    shutil.copyfile(default_model(runs,base),baseline)
    parent = json.loads(baseline.read_bytes())
    gate = ("Fresh validation and pooled two-test orders must improve correct or strict, correct/sim minute "
            "and end-to-end perception. Per order no loss of correct, strict, classified or single lifts; "
            "wrong and multi-lifts cannot rise. Same physical supply.")
    parameters = {"low": dict(height_fraction=.36, box_release_y_m=.044),
                  "middle": dict(height_fraction=.50, box_release_y_m=.049)}
    if return_only:
        parameters = {"side": dict(standby_xyz_m=[.332,-.128,.289],cross_s=.62,approach_s=.47),
                      "near": dict(standby_xyz_m=[.360,-.129,.280],cross_s=.59,approach_s=.39)}
        gate = ("Every validation and test order: identical actual supply, at least 3% more correct per "
                "physics minute; no fewer correct, strict, classified or single lifts; no increase in wrong "
                "or multi-lifts; all detected, no camera fallback, finger/stock contacts on return, "
                "or idle endpoint error above 15 mm.")
    sources = {name:sha(Path(__file__).with_name(name)) for name in (
        "conveyor_efficiency.py","train_conveyor_sorting.py","run_conveyor_sorting.py","sort_scene.py",
        "clutter_vision.py","conveyor_sorting_scene.py")}
    write(directory/"protocol.json",dict(seeds=seeds, count_per_order=count,baseline_sha256=sha(baseline),
          sources=sources,profiles=parameters, calibration_clearance_first=return_only,
          selection="Calibration only: most correct, then strict, single lifts, fewer multi-lifts, throughput.",
          gate=gate))
    print("EFFICIENCY ROUND",directory,flush=True)
    development = {}
    for name,settings in parameters.items():
        checkpoint = directory/(name+".json")
        if return_only:
            policy = dict(parent,conveyor_return=settings)
        else:
            policy = dict(parent,conveyor_pick=dict(height_fraction=settings["height_fraction"]),
                          release_y=dict(parent["release_y"],box=settings["box_release_y_m"]))
        write(checkpoint,policy)
        development[name],_ = order(rig,directory,"calibrate_"+name,seeds["calibration"],count,checkpoint)
    if len({r["supply_sha256"] for r in development.values()}) != 1:
        raise RuntimeError("Different calibration feeds; keeping the incumbent.")
    def rank(name):
        r = development[name]
        clear = not return_only or (r["travel"]["contact_picks"] == 0 and
                    r["travel"]["max_idle_error_m"] <= .015 and r["perception"]["camera_fallbacks"] == 0)
        return (clear,r["correct"],r["strict"],r["single_lifts"],-r["multi_lifts"],r["correct_per_sim_min"])
    selected = max(development,key=rank)
    candidate = directory/"candidate.json"
    shutil.copyfile(directory/(selected+".json"),candidate)
    frozen = sha(candidate)
    write(directory/"freeze.json",dict(selected=selected,candidate_sha256=frozen,calibration=development))
    paired = {}
    for index,split in enumerate(roles[1:]):
        paired[split] = {}
        sequence = ("baseline","candidate") if index%2==0 else ("candidate","baseline")
        for role in sequence:
            checkpoint = candidate if role=="candidate" else baseline
            paired[split][role],_ = order(rig,directory,split+"_"+role,seeds[split],count,checkpoint)
    by_split = {"validation":[paired["validation"]],"test":[paired["test_a"],paired["test_b"]]}
    gates = {k:decision(v,return_only) for k,v in by_split.items()}
    promote = all(gates.values())
    if sha(candidate)!=frozen or sha(default_model(runs,base))!=sha(baseline):
        raise RuntimeError("Model changed during comparison")
    if promote:
        pending = models/"current.tmp"
        shutil.copyfile(candidate,pending)
        pending.replace(models/"current.json")
    metrics = {split:{role:rates([p[role] for p in pairs]) for role in ("baseline","candidate")}
               for split,pairs in by_split.items()}
    write(directory/"summary.json",dict(selected=selected,candidate_sha256=frozen,paired=paired,
          metrics=metrics,gates=gates,promoted=promote,active_sha256=sha(default_model(runs,base))))
    print("EFFICIENCY COMPLETE",directory,gates,"promoted",promote,flush=True)
