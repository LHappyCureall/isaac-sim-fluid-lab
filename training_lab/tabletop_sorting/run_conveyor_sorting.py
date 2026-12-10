"""Send mixed parts down a live conveyor and sort them by wrist-independent overhead RGB-D."""
import argparse
from collections import Counter, deque
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
FEED_LOOKAHEAD = 11
BIN_CAPACITY = 12


def at_station(rig, profile, timings):
    from clutter_vision import observe
    from conveyor_sorting_scene import END_X, Y
    start = time.perf_counter()
    rgb,depth=rig.image()
    rig._last_station_depth = depth
    acquired = time.perf_counter()
    # Include the largest silhouette plus margin around the centroid gate.
    roi = (END_X-.032, END_X+.09, Y-.10, Y+.10) if profile else None
    views=[v for v in observe(rgb,depth,world_roi=roi,outline=rig.measure_outline)
           if END_X+.006 < v["xy"][0] < END_X+.05 and abs(v["xy"][1]-Y)<.061]
    timings["camera_s"] += acquired-start
    timings["feature_s"] += time.perf_counter()-acquired
    timings["frames"] += 1
    return min(views,key=lambda v:v["xy"][0]) if views else None


def wait_for_part(rig, snap, profile, timings):
    from cup_scene import DT
    previous=None
    start=rig.tick
    stopped_scans = 0
    period = .075 if profile else .16
    max_shift = .0022 * round(period/DT) / round(.16/DT)
    if getattr(rig, "early_scan", None) is not None:
        ready, previous = rig.early_scan.confirm(rig, timings, max_shift)
        if ready is not None:
            return ready
    while (rig.tick-start)*DT < 12:
        if rig.ending and not rig.admissions:
            return None
        rig.move(period, rig.target, .04)
        if snap and rig.tick-start >= round(1./DT) and not snap.exists():
            rig.snapshot(snap)
        if profile and rig.driving:
            previous = None
            stopped_scans = 0
            continue
        view=at_station(rig,profile,timings)
        if view and previous and np.linalg.norm(np.subtract(view["xy"],previous["xy"]))<max_shift:
            return view
        previous=view
        stopped_scans += 1
        if rig.return_profile and stopped_scans >= 8 and not np.allclose(rig.target, rig.park):
            # Only leave standby if a stopped belt still yields no stable sighting.
            rig.move(.65, rig.park, .04)
            timings["camera_fallbacks"] += 1
            previous = None
    return None


def classify_and_pick(rig, view, model, lanes, name, matrix):
    from clutter_stock import spec
    from clutter_trials import settled_in
    from clutter_vision import infer
    from run_sorting import evidence
    start_infer = time.perf_counter()
    kind,height,confidence=infer(view,model["vision"],matrix)
    initial_kind = kind
    if model.get("conveyor_barrel_refinement"):
        from conveyor_barrel_refinement import infer_correction
        kind, height, confidence = infer_correction(view, kind, height, confidence, model["conveyor_barrel_refinement"])
    if model.get("conveyor_dome_refinement"):
        from conveyor_dome_refinement import infer_dome_correction
        kind, height, confidence = infer_dome_correction(view, kind, height, confidence, model["conveyor_dome_refinement"])
    infer_s = time.perf_counter()-start_infer
    profile = model.get("conveyor_pick")
    z = view["z"]-.48*height/1000
    if profile:
        from conveyor_sorting_scene import TOP
        # The observed upper surface and the calibrated belt constrain grasp
        # height even when a visually similar prototype has another thickness.
        z = TOP + (view["z"]-TOP)*profile["height_fraction"]
    z = float(np.clip(z,.116,.195))
    observed_grasp_z = z
    offsets=(0.,-.032,.032,-.052,.052,-.016,.016)
    lane=offsets[lanes[kind]%len(offsets)]
    lanes[kind]+=1
    mode = "normal"
    close_s, throw_height, release_y = .34, .295, model["release_y"][kind]
    settings = model.get("round_handling")
    if settings and kind == "round" and view["shape"][5] <= 1.32:
        from conveyor_sorting_scene import TOP
        thickness = view["z"]-TOP
        if .013 <= thickness <= .0193:
            mode = "thin_round"
            z += settings["thin_lift_mm"] / 1000
            close_s = settings["thin_close_s"]
        elif .032 <= thickness <= .038:
            mode = "tall_round"
            throw_height = settings["tall_throw_z_m"]
            lane *= settings["tall_lane_scale"]
            release_y = settings["tall_release_y_m"]
    delivery = model.get("conveyor_delivery")
    if delivery:
        from conveyor_sorting_scene import TOP
        thickness = view["z"] - TOP
        if kind == "box" and thickness >= delivery["thick_box_threshold_m"]:
            mode = "thick_box"
            release_y = delivery["thick_box_release_y_m"]
            lane *= delivery["lane_scale"]
        elif kind == "round" and view["shape"][5] <= 1.32 and .013 <= thickness <= .0193:
            mode = "thin_round"
            z = observed_grasp_z + delivery["thin_round_z_offset_m"]
            close_s = delivery["thin_round_close_s"]
    landing = model.get("conveyor_landing")
    if landing and kind == "box":
        from conveyor_box_landing import box_target
        from conveyor_sorting_scene import TOP
        lane, release_y, throw_height = box_target(
            landing, lanes[kind] - 1, view["z"] - TOP, lane, release_y, throw_height)
    from sort_vision import BINS
    scheduled_lane = lane
    selection = None
    if getattr(rig, "landing_sensor", None) is not None:
        if model.get("conveyor_landing_2d"):
            from conveyor_landing_2d import measure_landing_2d
            from conveyor_sorting_scene import TOP
            lane, release_y, throw_height, selection = measure_landing_2d(
                rig, kind, BINS[kind], mode, throw_height, release_y,
                scheduled_lane, model["conveyor_landing_2d"],
                thickness_m=max(0., view["z"] - TOP))
        else:
            from conveyor_landing_choice import measure_landing
            lane, selection = measure_landing(rig, kind, BINS[kind], mode, throw_height,
                                              scheduled_lane, model.get("conveyor_landing_choice"))
            if model.get("conveyor_landing_guard"):
                from conveyor_landing_guard import guard_lane
                unguarded = lane
                lane = guard_lane(view, kind, scheduled_lane, lane, selection, model["conveyor_landing_guard"])
                selection.update(unguarded_lane_m=unguarded, guard_used=lane != unguarded, used=lane != scheduled_lane)
    yaw=0.
    if model.get("grasp")=="clear_jaws_v1":
        from clutter_incremental_policy import pick_angle
        yaw=pick_angle([view],0)
    rig.status(f"Tracking -> {kind.upper()} bin   |   picking")
    # Pose and destination are chosen from the camera. Identify physical contacts only afterwards.
    toss_motion = dict(park_observation_s=.34 if profile else .55)
    if model.get("conveyor_motion"):
        from conveyor_soft_motion import motion_kwargs
        motion = model["conveyor_motion"]
        toss_motion = motion_kwargs(model, profile, view_top_m=view["z"])
        if "min_grasp_z_m" in motion:
            z = max(z, float(motion["min_grasp_z_m"]))
        if mode == "thin_round" and "thin_round_close_s" in motion:
            close_s = float(motion["thin_round_close_s"])
        elif mode != "thin_round" and "close_s" in motion:
            close_s = float(motion["close_s"])
    residual_info = None
    throw_speed_override = None
    skip_row2_boost = False
    if model.get("conveyor_cnn_residual"):
        from conveyor_cnn_residual import compute_cnn_residual_throw
        st_depth = getattr(rig, "_last_station_depth", None)
        if st_depth is None:
            _, st_depth = rig.image()
        raw_bin, _ = rig.landing_sensor.get_data("distance_to_image_plane")
        if raw_bin is None:
            raise RuntimeError("Destination camera has no depth frame for CNN residual policy")
        bin_depth = np.asarray(raw_bin.numpy(), dtype=np.float32).squeeze()
        lane, release_y, throw_speed_override, residual_info = compute_cnn_residual_throw(
            st_depth, bin_depth, view, kind, mode, lane, release_y, throw_height, selection, model["conveyor_cnn_residual"]
        )
        skip_row2_boost = True
    elif model.get("conveyor_residual_toss"):
        from conveyor_residual_toss import compute_residual_throw
        lane, release_y, throw_speed_override, residual_info = compute_residual_throw(
            view, kind, mode, lane, release_y, throw_height, selection, model["conveyor_residual_toss"]
        )
        skip_row2_boost = True
    if model.get("conveyor_spline"):
        from conveyor_spline_motion import spline_toss
        scfg = model["conveyor_spline"]
        if "min_grasp_z_m" in scfg:
            z = max(z, float(scfg["min_grasp_z_m"]))
        if mode == "thin_round" and "thin_round_close_s" in scfg:
            close_s = float(scfg["thin_round_close_s"])
        elif mode != "thin_round" and "close_s" in scfg:
            close_s = float(scfg["close_s"])
        aim_y = float(selection.get("expected_y_m", BINS[kind][1])) if selection else BINS[kind][1]
        tr,start,opened,applied=spline_toss(rig,None,view["xy"],kind,release_y,lane,0,None,
                                            pick_z=z,pick_yaw=yaw,close_s=close_s,
                                            throw_height_m=throw_height,view_top_m=view["z"],
                                            spline_cfg=scfg,
                                            throw_speed_override=throw_speed_override,
                                            visual_settle_cfg=model.get("conveyor_visual_settle"),
                                            skip_row2_boost=skip_row2_boost,
                                            aim_xy=(BINS[kind][0]+lane, aim_y))
    else:
        tr,start,opened,applied=rig.toss(None,view["xy"],kind,release_y,lane,0,None,
                                        pick_z=z,pick_yaw=yaw,
                                        close_s=close_s, throw_height_m=throw_height, **toss_motion)
    j=rig.names.index(name)
    lifted=((tr[:opened,:,7:9].min(axis=2)>.025)&(tr[:opened,:,3]>.21)).sum(axis=0)>=6
    ev=evidence(name,kind,tr[:,j],start,applied,size_mm=spec(name)[1:])
    location=next((bin_name for bin_name in ("round","box") if settled_in(tr[-36:,j],name,bin_name)),None)
    from cup_scene import DT
    from panda_ik import fk
    measured_q = rig.arm.get_dof_positions()[0,rig.dofs]
    hand = fk(measured_q)[0]["panda_hand"]
    tcp = hand[:3,3] + .100*hand[:3,2]
    return_contact = bool(np.any(tr[rig.return_trace_start:,:,7:9] > .025))
    return dict(predicted=kind,confidence=float(confidence),camera_xy=view["xy"],camera_top_m=view["z"], optical_shape=view["shape"], optical_outline=view.get("shape_extra_v1"),
                initial_kind=initial_kind, round_mode=mode, close_s=close_s, throw_height_m=throw_height, release_y_m=release_y,
                lane_m=lane, scheduled_lane_m=scheduled_lane, landing_selection=selection,
                landing_aim_x_m=BINS[kind][0]+lane,
                landing_abs_x_error_mm=1000*abs(ev["final_xyz"][0]-(BINS[kind][0]+lane)),
                residual_toss=residual_info,
                visual_settle=getattr(rig, "visual_settle_info", None),
                after_pick_xyz_m=ev["final_xyz"], after_pick_speed_m_s=ev["last_sample_speed_m_s"],
                bilateral_peak_n=float(tr[:opened,j,7:9].min(axis=1).max()),
                highest_preopen_m=float(tr[:opened,j,3].max()),
                approach_s=rig.approach_ticks*DT, return_s=rig.return_ticks*DT,
                idle_tcp_m=tcp.tolist(), idle_error_m=float(np.linalg.norm(tcp-rig.target)),
                return_finger_contact=return_contact,
                inference_s=infer_s, commanded_grasp_z_m=z,
                multi_lift=bool(lifted.sum()>1),lifted_names=[rig.names[k] for k in np.flatnonzero(lifted)],
                lifted_alone=bool(lifted[j] and lifted.sum()==1),after_pick_bin=location,dynamic=bool(ev["dynamic"]),
                target_settled=bool(ev["settled"]),opening=applied,flight_mm=ev["free_forward_mm"],
                release_outside_front_rim=ev["release_outside_front_rim"],
                release_forward_m_s=ev["release_forward_m_s"],air_frames=ev["air_frames"]), tr[-36:].copy()


def recipes(seed, count):
    """Generate a reproducible supply independent of robot outcomes."""
    from clutter_stock import STOCK
    rng = np.random.default_rng(seed)
    stock = {kind: sorted(n for n in STOCK if STOCK[n][0] == kind) for kind in ("round", "box")}
    recent = {kind: deque(maxlen=14) for kind in stock}
    sequence = 0
    while count is None or sequence < count:
        for kind in rng.permutation(("round", "box")):
            if count is not None and sequence >= count:
                return
            name = str(rng.choice([n for n in stock[kind] if n not in recent[kind]]))
            recent[kind].append(name)
            sequence += 1
            yield sequence, (name, float(rng.uniform(-np.pi, np.pi)), float(rng.uniform(-.016, .016)),
                             int(rng.integers(6)), float(rng.uniform(.013, .032)))


def grade(row, final):
    correct = final == row["expected"]
    strict = correct and row["predicted"] == final and row["lifted_alone"] and row["dynamic"] and row["target_settled"]
    return dict(pieces=1, detected=int(row["predicted"] is not None), classified=int(row["predicted"] == row["expected"]),
                correct=int(correct), wrong=int(final is not None and not correct), strict=int(strict),
                multi_lifts=int(row["multi_lift"]))


def run(rig, args, root, model):
    from clutter_stock import spec, variant
    from clutter_trials import record, settled_in
    from conveyor_sorting_scene import END_X, INLET_X, Y
    from cup_scene import DT

    rig.measure_outline = bool(getattr(args,"collect_labels",False) or model["vision"].get("refined"))
    rig.return_profile = model.get("conveyor_return")
    rig.early_scan = None
    if model.get("conveyor_early_scan"):
        from conveyor_early_scan import PROFILE, EarlyScan
        if model["conveyor_early_scan"] != PROFILE:
            raise ValueError("Unrecognized early station observation profile")
        rig.early_scan = EarlyScan(at_station, model["conveyor_pick"])
    if model.get("conveyor_landing_choice") is not None or model.get("conveyor_landing_2d") is not None:
        from conveyor_landing_choice import attach_bin_camera
        attach_bin_camera(rig)
    if getattr(args, "recipes_fn", None) is not None:
        supply = args.recipes_fn(args.seed, args.count)
    elif getattr(args,"focused",False):
        from conveyor_round_training import focused_recipes
        supply = focused_recipes(args.seed,args.count)
    else:
        supply = recipes(args.seed, args.count)
    next_item = next(supply, None)
    issued = {}
    retained = {}  # In placement order, including the bin where each part first settled.
    archived = Counter(pieces=0, detected=0, classified=0, correct=0, wrong=0, strict=0, multi_lifts=0)
    lanes = Counter()
    totals = Counter()
    travel = dict(observed=0, approach_s=0., return_s=0., contact_picks=0, max_idle_error_m=0.)
    shipped = 0
    completed = 0
    last_frames = None
    wall = time.monotonic()
    matrix = np.array([r["shape"] for r in model["vision"]["training"]])

    def bin_of(name):
        frames = last_frames[:, rig.names.index(name)]
        return next((k for k in ("round", "box") if settled_in(frames, name, k)), None)

    def finalize(row, location, reason):
        marks = grade(row, location)
        archived.update(marks)
        record(root/"results.jsonl", dict(row, final_bin=location, correct=bool(marks["correct"]),
                                         strict=bool(marks["strict"]), assessment=reason, assessment_tick=rig.tick))

    def dispatch(name, reason):
        nonlocal shipped
        row = retained.pop(name)
        location = bin_of(name)
        finalize(row, location, reason)
        if location is not None:
            shipped += 1
        record(root/"outfeed.jsonl", dict(piece=row["piece"], source_sequence=row["source_sequence"], name=name,
                                         tick=rig.tick, final_bin=location, reason=reason))
        rig.unload(name)

    def checkpoint(finished):
        scores = archived.copy()
        in_bins = Counter()
        # Recheck actual containment after later impacts before scoring or shipping.
        for name, row in retained.items():
            location = bin_of(name)
            if location is not None:
                in_bins[location] += 1
            if finished:
                finalize(row, location, "end_of_stream")
            scores.update(grade(row, location))
        elapsed = rig.tick * DT
        summary = dict(seed=args.seed, requested=args.count, feed_mode="rolling", finished=finished,
                       **scores, physics_s=round(elapsed,3), wall_s=round(time.monotonic()-wall,2),
                       model_sha256=args.model_sha, max_on_belt=rig.max_on_belt, admitted=rig.feed_count,
                       shipped=shipped, in_bins=dict(in_bins), bin_capacity=BIN_CAPACITY,
                       supply_sha256=rig.feed_hash.hexdigest(),
                       correct_per_sim_min=round(scores["correct"]*60/elapsed,3),
                       perception=dict(totals), single_lifts=int(totals["single_lifts"]), travel=travel)
        pending = root/"summary.tmp"
        pending.write_text(json.dumps(summary, indent=2), encoding="utf8")
        pending.replace(root/"summary.json")
        return scores

    while True:
        if rig.ending:
            issued = {n: seq for n, seq in issued.items() if n in rig.admissions}
        while not rig.ending and next_item is not None and len(issued) < FEED_LOOKAHEAD:
            sequence, recipe = next_item
            sku = recipe[0]
            free = [n for n in rig.names if n not in retained and n not in issued]
            name = next((n for n in free if variant(n) == sku), None)
            if name is None:
                # At most 24 bin residents and 10 reservations, versus 36
                # bodies of either category. A busy SKU never empties a bin.
                name = next(n for n in free if spec(n)[0] == spec(sku)[0])
            issued[name] = sequence
            rig.pending.append((name, *recipe[1:]))
            next_item = next(supply, None)
        if not issued:
            break
        number = completed + 1
        rig.status(f"Pick {number}  |  admitted {rig.feed_count}  |  shipped {shipped}")
        timings = dict(frames=0, camera_s=0., feature_s=0., camera_fallbacks=0)
        wait_tick = rig.tick
        view = wait_for_part(rig, root/"infeed.png" if args.snapshot and number == 1 else None,
                             model.get("conveyor_pick"), timings)
        timings["wait_sim_s"] = (rig.tick-wait_tick)*DT
        if rig.ending and not rig.admissions:
            break
        xyz = rig.bodies.get_transforms()[:, :3]
        target = view["xy"] if view is not None else (END_X, Y)
        distances = sorted((float(np.linalg.norm(xyz[rig.names.index(n), :2]-target)), n)
                           for n in issued if n in rig.admissions)
        name = distances[0][1] if distances else next(iter(issued))
        seq = issued.pop(name)
        admitted_at = rig.admissions.pop(name, None)
        if admitted_at is None:
            rig.pending = deque(r for r in rig.pending if r[0] != name)
        row = dict(piece=number, source_sequence=seq, name=variant(name), body=name, expected=spec(name)[0], entry_x_m=INLET_X,
                   admission_tick=admitted_at, entry_spacing_m=rig.entry_spacing.pop(name,None),
                   inspection_tick=rig.tick, inspection_xyz_m=xyz[rig.names.index(name)].tolist(), multi_lift=False,
                   queued_at_inspection=len(rig.admissions))
        if view is not None and distances:
            if getattr(args,"collect_labels",False) and distances[0][0] <= .010 and (
                    len(distances)==1 or distances[1][0]-distances[0][0] > .008):
                record(root/"labels.jsonl",dict(piece=number,name=variant(name),shape=view["shape"],match_m=distances[0][0],
                        shape_extra_v1=view["shape_extra_v1"],z=view["z"],pixels=view["pixels"]))
            if args.snapshot and number in (1,9):
                rig.snapshot(root/("queue.png" if number==1 else "ninth_pick.png"))
                if number == 1:
                    rig.action_snapshot=(rig.tick+round(2.62/DT),root/"in_action.png")
            result,last_frames = classify_and_pick(rig,view,model,lanes,name,matrix)
            row.update(result)
            travel["observed"] += 1
            travel["approach_s"] += row["approach_s"]
            travel["return_s"] += row["return_s"]
            travel["contact_picks"] += row["return_finger_contact"]
            travel["max_idle_error_m"] = max(travel["max_idle_error_m"],row["idle_error_m"])
        else:
            row.update(predicted=None,lifted_alone=False,dynamic=False,after_pick_bin=None,target_settled=False,
                       reason="no_stable_camera_detection")
            rig.watch, rig.trace = None, []
            rig.move(.30,rig.target,.04)
            last_frames = np.asarray(rig.trace[-36:])
            rig.trace = None
        timings["inference_s"] = row.get("inference_s",0.)
        totals.update(timings)
        totals["single_lifts"] += int(row["lifted_alone"])
        row["perception"] = timings
        row["completion_tick"] = rig.tick
        record(root/"picks.jsonl",row)
        location = row["after_pick_bin"]
        if location is None:
            finalize(row,None,"rejected")
            rig.unload(name)
        else:
            retained[name] = row
            occupants = [n for n,r in retained.items() if r["after_pick_bin"] == location]
            if len(occupants) > BIN_CAPACITY:
                dispatch(occupants[0], "bin_capacity")
        completed += 1
        checkpoint(False)
        print(f"PART {completed} {name}: {location}  |  belt queue {len(rig.admissions)}  |  shipped {shipped}",flush=True)

    scores = checkpoint(True)
    rig.status(f"Finished  |  sorted {scores['correct']} / {completed}  |  shipped {shipped}")
    if args.snapshot:
        rig.snapshot(root/"sorted.png")
    print("STREAM COMPLETE", scores, flush=True)
    return scores




def setup_paths():
    sdk=Path(os.environ["ISAAC_PATH"]).resolve()
    workspace=next((path for path in HERE.parents if (path/"projects/franka_cup_cell/cup_scene.py").is_file()),sdk)
    for sub in ("training_lab/tabletop_sorting","projects/franka_cup_cell","projects/franka_air_hockey",
                "training_lab/cup_handling/vision_training"):
        sys.path.append(str(workspace/sub))
    return workspace/"training_lab/runs/tabletop_sorting",workspace/"training_lab/tabletop_sorting/clutter_model.json"


def default_model(root,base):
    champion=root/"conveyor_models/current.json"
    return champion if champion.is_file() else base


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--count",type=int,help="Stop after this many pieces")
    mode.add_argument("--continuous",action="store_true",help="Keep feeding a rolling queue until stopped (GUI default)")
    mode.add_argument("--transfer-shapes",action="store_true",help="Run one eight-piece order of four additional outline families")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--headless",action="store_true")
    p.add_argument("--exit-on-complete",action="store_true",help="Close the GUI at the end of a finite order")
    p.add_argument("--snapshot",action="store_true",help="Save infeed, ninth pick and final overview images")
    p.add_argument("--model",type=Path)
    args=p.parse_args()
    extra_parts = ()
    if args.transfer_shapes:
        from conveyor_general_stock import EXTRA_STOCK, transfer_recipes
        args.count = len(EXTRA_STOCK)
        args.recipes_fn = transfer_recipes
        extra_parts = EXTRA_STOCK
    if args.count is not None and args.count<1 or args.seed is not None and args.seed<0:
        p.error("Expected positive count and non-negative seed")
    if args.headless and args.count is None and not args.continuous:
        p.error("Specify --count or --continuous for a headless run")
    if args.seed is None:
        args.seed=secrets.randbits(32)
    output,base=setup_paths()
    args.model=args.model or default_model(output,base)
    raw=args.model.read_bytes()
    args.model_sha=sha256(raw).hexdigest()
    model=json.loads(raw)
    root=output/("conveyor_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    root.mkdir(parents=True,exist_ok=False)
    print("RUN",root,"seed",args.seed,flush=True)
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":args.headless,"renderer":"RayTracedLighting","width":1280,"height":800,
        "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                      "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    status=1
    try:
        from conveyor_sorting_scene import ConveyorRig
        rig=ConveyorRig(app,not args.headless,extra_parts=extra_parts)
        run(rig,args,root,model)
        status=0
        if not args.headless and not args.exit_on_complete:
            rig.world.pause()
            while app.is_running():
                app.update()
    except (KeyboardInterrupt, InterruptedError) as exc:
        reason = str(exc) or "Keyboard interrupt"
        print(f"Stopped ({reason}). Completed picks are in {root}", flush=True)
        status=0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


if __name__=="__main__":
    main()
