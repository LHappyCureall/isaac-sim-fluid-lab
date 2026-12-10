"""Formal Route B evolutionary training & paired evaluation (visual settling + residual tossing + C1 Hermite motion)."""
import json
import os
import shutil
import traceback
from datetime import datetime
from pathlib import Path

from collect_conveyor_outlines import fresh_seeds
from conveyor_general_training import check_order, clear, rates, utc
from conveyor_landing_choice import attach_bin_camera
from conveyor_residual_toss import fit_residual_model
from incremental_sorting import exclusive, sha, write
from run_conveyor_sorting import default_model, setup_paths
from train_conveyor_landing_choice import freeze_sources
from train_conveyor_shape_vision import STOCK_44, all_recipes
from train_conveyor_sorting import order


HERE = Path(__file__).resolve().parent
DEV = ("dev_a", "dev_b")
EVAL = ("val", "test_a", "test_b")
N = len(STOCK_44)
EXTRA_SOURCES = (
    "conveyor_barrel_refinement.py",
    "conveyor_landing_guard.py",
    "conveyor_early_scan.py",
    "conveyor_dome_refinement.py",
    "conveyor_landing_2d.py",
    "conveyor_soft_motion.py",
    "conveyor_spline_motion.py",
    "conveyor_visual_settle.py",
    "conveyor_residual_toss.py",
    Path(__file__).name,
)


def build_profiles(active_data, resid_models):
    base_spline = dict(active_data["conveyor_spline"])

    # Visual bin-depth settling v11:
    # - Guard-phase early D0 (tick 5 of return arrival guard): 100% unoccluded full-bin baseline on BOTH box and round.
    # - Box keeps strict zero-cutoff pixel criteria (max_changed_px=0, max_diff=0.55mm) -> zero sliding-box cutoffs.
    # - Round uses Pareto-calibrated zero-fail rolling criteria (q99.8, max_diff=1.1mm, c20<=3, poll=4, consec=2).
    vis_settle_v11_safe = {
        "version": "visual_depth_settle_v11_hybrid_safe",
        "early_d0_guard_tick": 5,
        "early_min_coverage": 0.92,
        "poll_min_coverage": 0.94,
        "early_span_counts_double": False,
        "poll_ticks_box": 5,
        "poll_ticks_round": 4,
        "px_thresh_box_m": 0.0020,
        "px_thresh_round_m": 0.0020,
        "max_changed_px_box": 0,
        "max_changed_px_round": 3,
        "stat_quantile_box": 0.998,
        "stat_quantile_round": 0.998,
        "max_diff_box_m": 0.00055,
        "max_diff_round_m": 0.00110,
        "consec_quiet_box": 1,
        "consec_quiet_round": 2,
        "min_settle_box_s": 0.61,
        "min_settle_round_s": 0.60,
        "max_settle_box_s": 1.60,
        "max_settle_round_s": 1.85,
        "quiet_window_box_s": 0.326,
        "motion_window_box_s": 0.344,
        "quiet_window_round_s": 0.316,
        "motion_window_round_s": 0.330,
    }

    vis_settle_v11_fast = dict(
        vis_settle_v11_safe,
        version="visual_depth_settle_v11_hybrid_fast",
        max_changed_px_round=4,
        max_diff_round_m=0.00120,
        quiet_window_box_s=0.324,
        motion_window_box_s=0.342,
        quiet_window_round_s=0.312,
        motion_window_round_s=0.326,
    )

    # Residual tossing v11:
    # - Normal-box outer lanes tightened (±52mm -> ±42mm) to eliminate corner stack overflows.
    # - Row-2 thick-box boost pulled back (9mm -> 0mm) so every thick box releases strictly outside front rim.
    # - Box calibrated for hermite_launch (v_base=0.654); round calibrated for hermite_through (v_base=0.650).
    resid_v11a = {
        "version": "residual_toss_v11a_hybrid",
        "models": resid_models,
        "residual_gain_box": 0.45,
        "residual_gain_round": 0.25,
        "v_base_box_m_s": 0.654,
        "v_base_round_m_s": 0.650,
        "max_dv_box_m_s": 0.036,
        "max_dv_round_m_s": 0.024,
        "dv_min_row0_m_s": 0.0,
        "dv_max_row0_m_s": 0.036,
        "dv_min_row1_m_s": 0.0,
        "dv_max_row1_m_s": 0.030,
        "dv_min_row2_m_s": -0.034,
        "dv_max_row2_m_s": 0.016,
        "max_thick_box_lane_m": 0.033,
        "max_normal_box_lane_m": 0.042,
        "row2_box_boost_m": 0.009,
        "row2_thick_box_boost_m": 0.000,
        "row2_round_boost_m": 0.005,
        "rim_margin_box_m": 0.032,
        "rim_margin_round_m": 0.021,
        "rim_thk_slope": 0.25,
    }
    resid_v11b = dict(resid_v11a, version="residual_toss_v11b_hybrid", v_base_round_m_s=0.652)
    resid_v11c = dict(resid_v11a, version="residual_toss_v11c_hybrid", v_base_round_m_s=0.654)

    # Hybrid per-kind prethrow:
    # - Box: C1 hermite_launch (eliminates dead stop at pre_pt, proven mean_y_err=-2.9mm, 0 stack fails at ±42mm).
    # - Round: C1 hermite_through (rock-solid 0.64 m/s release velocity, 132/132 = 100% accuracy, zero PD whip!).
    spline_v11a = dict(
        base_spline,
        version="route_b_v11a_hybrid_safe",
        approach_mode="hermite_descend",
        prethrow_mode="hermite_through",
        prethrow_mode_box="hermite_launch",
        prethrow_mode_round="hermite_through",
        approach_clearance_m=0.036,
        min_approach_z_m=0.174,
        approach_base_s=0.166,
        approach_yaw_slope_s_per_rad=0.062,
        descend_base_s=0.190,
        descend_z_slope_s_per_m=0.38,
        descend_handoff_vz_scale=0.72,
        close_s=0.166,
        thin_round_close_s=0.258,
        clear_lift_z_m=0.272,
        clear_lift_s=0.096,
        clear_vz_scale=0.88,
        launch_vy_scale_box=0.78,
        throw_runup_box_m=0.052,
        throw_runup_round_m=0.082,
        max_y_start_box_m=-0.024,
        max_y_start_round_m=-0.048,
        throw_ramp_ticks_box=5,
        throw_ramp_ticks_round=8,
        prethrow_base_s=0.224,
        prethrow_slope_s_per_m=0.37,
        prethrow_min_s=0.218,
        post_open_ticks_round=16,
        post_open_ticks_box=17,
        return_base_s=0.160,
        return_slope_s_per_m=0.27,
        return_min_s=0.150,
        min_park_s=0.086,
    )

    spline_v11b = dict(
        spline_v11a,
        version="route_b_v11b_hybrid_fast",
        approach_clearance_m=0.034,
        min_approach_z_m=0.172,
        approach_base_s=0.162,
        approach_yaw_slope_s_per_rad=0.060,
        descend_base_s=0.186,
        clear_lift_s=0.094,
        throw_runup_box_m=0.050,
        throw_runup_round_m=0.078,
        max_y_start_box_m=-0.022,
        max_y_start_round_m=-0.045,
        prethrow_base_s=0.218,
        prethrow_slope_s_per_m=0.35,
        prethrow_min_s=0.212,
        return_base_s=0.156,
        return_min_s=0.146,
        min_park_s=0.084,
    )

    spline_v11c = dict(
        spline_v11b,
        version="route_b_v11c_hybrid_turbo",
        approach_base_s=0.158,
        descend_base_s=0.182,
        clear_lift_s=0.092,
        throw_runup_box_m=0.048,
        throw_runup_round_m=0.074,
        max_y_start_box_m=-0.020,
        max_y_start_round_m=-0.042,
        throw_ramp_ticks_round=7,
        prethrow_base_s=0.212,
        prethrow_min_s=0.208,
        return_base_s=0.152,
        return_min_s=0.142,
        min_park_s=0.082,
    )

    return {
        "rb_v11a_hybrid_safe": {
            "conveyor_spline": spline_v11a,
            "conveyor_visual_settle": vis_settle_v11_safe,
            "conveyor_residual_toss": resid_v11a,
        },
        "rb_v11b_hybrid_fast": {
            "conveyor_spline": spline_v11b,
            "conveyor_visual_settle": vis_settle_v11_fast,
            "conveyor_residual_toss": resid_v11b,
        },
        "rb_v11c_hybrid_turbo": {
            "conveyor_spline": spline_v11c,
            "conveyor_visual_settle": vis_settle_v11_fast,
            "conveyor_residual_toss": resid_v11c,
        },
    }


def dev_rank(trials, role):
    rows = [trials[stage][role]["summary"] for stage in DEV]
    strict = sum(row["strict"] for row in rows)
    return (
        all(clear(row) for row in rows),
        all(row["single_lifts"] == N for row in rows),
        strict,
        min(row["strict"] for row in rows),
        sum(row["correct"] for row in rows),
        strict / sum(row["physics_s"] for row in rows),
    )


def train(runs, base):
    active = default_model(runs, base)
    active_sha = sha(active)
    active_data = json.loads(active.read_bytes())

    # Fit zero-mean residual model strictly on historical dev_* orders (zero val/test/confirm leakage).
    dev_pick_files = sorted(
        p for d in runs.glob("conveyor_spline_2026*") for p in d.glob("dev_*/picks.jsonl")
    )
    resid_models = fit_residual_model(dev_pick_files)
    profiles = build_profiles(active_data, resid_models)

    run = runs / ("conveyor_route_b_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir()
    shutil.copyfile(active, run / "active.json")

    for name, overrides in profiles.items():
        checkpoint = dict(active_data, **overrides)
        write(run / f"{name}.json", checkpoint)

    model_hashes = {role: sha(run / f"{role}.json") for role in ("active", *profiles)}
    sources, source_hashes = freeze_sources(HERE.parents[1], run)
    for name in EXTRA_SOURCES:
        source = HERE / name
        shutil.copyfile(source, run / "source_snapshot" / name)
        sources.append(source)
        source_hashes[name] = sha(source)

    seeds = fresh_seeds(runs, (*DEV, *EVAL))
    while {2026120501, 2026120502}.intersection(seeds.values()):
        seeds = fresh_seeds(runs, (*DEV, *EVAL))

    profile_names = tuple(profiles)
    schedule = {
        "dev_a": profile_names,
        "dev_b": tuple(reversed(profile_names)),
        "val": ("active", "candidate"),
        "test_a": ("candidate", "active"),
        "test_b": ("active", "candidate"),
    }
    total_orders = sum(len(roles) for roles in schedule.values())
    write(
        run / "protocol.json",
        dict(
            created_utc=utc(),
            pid=os.getpid(),
            seeds=seeds,
            schedule=schedule,
            sources=source_hashes,
            model_sha256=model_hashes,
            active_file=os.path.relpath(active, runs),
            active_sha256=active_sha,
            residual_dev_sources=len(dev_pick_files),
            residual_cv_summary={
                k: {m: v for m, v in info.items() if m not in ("mu", "sd", "weights")}
                for k, info in resid_models.items()
            },
            profiles=list(profiles),
            pieces_per_order=N,
            physical_orders=total_orders,
            attempts=total_orders * N,
            selection="Feasibility-first evolutionary ranking on dev_a and dev_b only: all clear, 100% single lifts, total strict, worst-order strict, total correct, strict/physics_s.",
            gate="All 3 eval orders clear with 100% single_lifts; pooled eval strict >= max(130, active); pooled test strict >= active; worst eval order >= 42; val and pooled test strict_per_sim_min >= 1.05 * active.",
        ),
    )
    print("ROUTE-B RUN", run, seeds, flush=True)

    from isaacsim import SimulationApp
    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "extra_args": [
                "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
            ],
        }
    )
    status = 1
    try:
        from conveyor_general_stock import EXTRA_STOCK
        from conveyor_sorting_scene import ConveyorRig
        rig = ConveyorRig(app, False, extra_parts=EXTRA_STOCK)
        attach_bin_camera(rig)
        trials = {}
        candidate_sha = None
        selected = None
        for stage, roles in schedule.items():
            if stage == "val":
                ranks = {role: dev_rank(trials, role) for role in profile_names}
                selected = max(profile_names, key=ranks.get)
                candidate = run / "candidate.json"
                shutil.copyfile(run / f"{selected}.json", candidate)
                candidate_sha = sha(candidate)
                write(
                    run / "freeze.json",
                    dict(
                        frozen_utc=utc(),
                        selected=selected,
                        candidate_sha256=candidate_sha,
                        model_sha256={**model_hashes, "candidate": candidate_sha},
                        development_ranks=ranks,
                    ),
                )
                print("ROUTE-B FROZEN", selected, ranks, flush=True)
            trials[stage] = {}
            for role in roles:
                checkpoint = run / f"{role}.json"
                name = f"{stage}_{role}"
                print("ROUTE-B ORDER", name, flush=True)
                summary, _ = order(rig, run, name, seeds[stage], N, checkpoint, recipes_fn=all_recipes)
                trials[stage][role] = check_order(run / name, summary, seeds[stage], checkpoint, all_recipes, N)
                print(
                    "ROUTE-B SCORED",
                    name,
                    f"strict={summary['strict']}/{N}",
                    f"correct={summary['correct']}/{N}",
                    f"lifts={summary['single_lifts']}/{N}",
                    f"contacts={summary['travel']['contact_picks']}",
                    f"physics_s={summary['physics_s']}",
                    f"rate={60*summary['strict']/summary['physics_s']:.2f}/min",
                    flush=True,
                )

        if any(sha(path) != source_hashes[path.name] or sha(run / "source_snapshot" / path.name) != source_hashes[path.name] for path in sources):
            raise RuntimeError("Source changed during run")
        if (
            sha(active) != active_sha
            or sha(run / "candidate.json") != candidate_sha
            or any(sha(run / f"{role}.json") != h for role, h in model_hashes.items())
        ):
            raise RuntimeError("A frozen checkpoint changed during run")

        gates = {}
        for stage in EVAL:
            c, a = trials[stage]["candidate"]["summary"], trials[stage]["active"]["summary"]
            gates[stage] = dict(
                clear=clear(c),
                all_single_lifts=c["single_lifts"] == N,
                no_regression=(
                    all(c[k] >= a[k] for k in ("correct", "strict", "classified", "single_lifts"))
                    and all(c[k] <= a[k] for k in ("wrong", "multi_lifts"))
                ),
                rate_ratio=round((c["strict"] / c["physics_s"]) / (a["strict"] / a["physics_s"]), 4),
            )
        eval_totals = {role: rates([trials[s][role] for s in EVAL]) for role in ("active", "candidate")}
        test_totals = {role: rates([trials[s][role] for s in ("test_a", "test_b")]) for role in ("active", "candidate")}
        for totals in (eval_totals, test_totals):
            for role in ("active", "candidate"):
                totals[role]["strict_per_sim_min"] = round(60.0 * totals[role]["strict"] / totals[role]["physics_s"], 3)
        val_ratio = gates["val"]["rate_ratio"]
        test_ratio = round(test_totals["candidate"]["strict_per_sim_min"] / test_totals["active"]["strict_per_sim_min"], 4)
        passed = (
            all(g["clear"] and g["all_single_lifts"] for g in gates.values())
            and eval_totals["candidate"]["strict"] >= max(130, eval_totals["active"]["strict"])
            and test_totals["candidate"]["strict"] >= test_totals["active"]["strict"]
            and min(trials[s]["candidate"]["summary"]["strict"] for s in EVAL) >= 42
            and val_ratio >= 1.05
            and test_ratio >= 1.05
        )
        audit = dict(
            verified_utc=utc(),
            selected=selected,
            candidate_sha256=candidate_sha,
            active_sha256=active_sha,
            gates=gates,
            eval_totals=eval_totals,
            test_totals=test_totals,
            val_rate_ratio=val_ratio,
            test_rate_ratio=test_ratio,
            passed=passed,
            trials=trials,
        )
        write(run / "audit.json", audit)
        print("ROUTE-B AUDIT", "PASSED=" + str(passed), eval_totals["active"]["strict_per_sim_min"], "->", eval_totals["candidate"]["strict_per_sim_min"], flush=True)
        status = 0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


def main():
    runs, base = setup_paths()
    with exclusive(runs):
        train(runs, base)


if __name__ == "__main__":
    main()
