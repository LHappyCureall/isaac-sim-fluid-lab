"""Calibrate fast non-contact transit and soft-landing kinematics against the active conveyor model."""

import json
import os
import shutil
import traceback
from datetime import datetime
from pathlib import Path

from collect_conveyor_outlines import fresh_seeds
from conveyor_general_training import check_order, clear, rates, utc
from conveyor_landing_choice import attach_bin_camera
from conveyor_soft_motion import PROFILES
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
    Path(__file__).name,
)


def dev_rank(trials, role):
    rows = [trials[stage][role]["summary"] for stage in DEV]
    strict = sum(row["strict"] for row in rows)
    return (
        all(clear(row) for row in rows),
        strict,
        min(row["strict"] for row in rows),
        sum(row["correct"] for row in rows),
        strict / sum(row["physics_s"] for row in rows),
    )


def train(runs, base):
    active = default_model(runs, base)
    active_sha = sha(active)
    if len(PROFILES) != 2 or {"active", "candidate"}.intersection(PROFILES):
        raise ValueError("Expected two motion candidate profiles")

    run = runs / ("conveyor_fast_soft_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir()
    shutil.copyfile(active, run / "active.json")
    active_data = json.loads(active.read_bytes())

    for name, overrides in PROFILES.items():
        checkpoint = dict(active_data, **overrides)
        write(run / f"{name}.json", checkpoint)

    model_hashes = {role: sha(run / f"{role}.json") for role in ("active", *PROFILES)}
    sources, source_hashes = freeze_sources(HERE.parents[1], run)
    for name in EXTRA_SOURCES:
        source = HERE / name
        shutil.copyfile(source, run / "source_snapshot" / name)
        sources.append(source)
        source_hashes[name] = sha(source)

    seeds = fresh_seeds(runs, (*DEV, *EVAL))
    while {2026120501, 2026120502}.intersection(seeds.values()):
        seeds = fresh_seeds(runs, (*DEV, *EVAL))

    profile_names = tuple(PROFILES)
    schedule = {
        "dev_a": profile_names,
        "dev_b": tuple(reversed(profile_names)),
        "val": ("active", "candidate"),
        "test_a": ("candidate", "active"),
        "test_b": ("active", "candidate"),
    }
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
            profiles=PROFILES,
            pieces_per_order=N,
            physical_orders=10,
            attempts=10 * N,
            selection="Select between the two motion/landing profiles on dev_a and dev_b only. Rank by all clear, total strict, worst-order strict, total correct, strict/physics_s.",
            gate="On each of val, test_a, test_b: candidate must be clear with no regression vs active in correct, strict, classified, single_lifts, wrong or multi_lifts; and on both val and pooled test_a+test_b improve strict, correct, or correct/sim min by >=3% over active. Auto-promote to conveyor_models/current.json when passed.",
        ),
    )
    print("FAST_SOFT RUN", run, seeds, flush=True)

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
                print("FAST_SOFT FROZEN", selected, ranks, flush=True)
            trials[stage] = {}
            for role in roles:
                checkpoint = run / f"{role}.json"
                name = f"{stage}_{role}"
                print("FAST_SOFT ORDER", name, flush=True)
                summary, _ = order(rig, run, name, seeds[stage], N, checkpoint, recipes_fn=all_recipes)
                trials[stage][role] = check_order(run / name, summary, seeds[stage], checkpoint, all_recipes, N)
                print(
                    "FAST_SOFT SCORED",
                    name,
                    f"strict={summary['strict']}/{N}",
                    f"correct={summary['correct']}/{N}",
                    f"classified={summary['classified']}/{N}",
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
                no_regression=(
                    all(c[k] >= a[k] for k in ("correct", "strict", "classified", "single_lifts"))
                    and all(c[k] <= a[k] for k in ("wrong", "multi_lifts"))
                ),
                faster=c["correct"] / c["physics_s"] >= 1.03 * a["correct"] / a["physics_s"],
                all_strict=all(c[k] == N for k in ("strict", "correct", "classified", "detected", "single_lifts")),
            )
        test_metrics = {
            role: rates([trials[stage][role] for stage in EVAL[1:]]) for role in ("active", "candidate")
        }
        val_c, val_a = trials["val"]["candidate"]["summary"], trials["val"]["active"]["summary"]
        tc, ta = test_metrics["candidate"], test_metrics["active"]
        val_better = (
            val_c["strict"] > val_a["strict"]
            or val_c["correct"] > val_a["correct"]
            or val_c["correct"] / val_c["physics_s"] >= 1.03 * val_a["correct"] / val_a["physics_s"]
        )
        test_better = (
            tc["strict"] > ta["strict"]
            or tc["correct"] > ta["correct"]
            or tc["correct_per_sim_min"] >= 1.03 * ta["correct_per_sim_min"]
        )
        eligible = (
            all(g["clear"] and g["no_regression"] for g in gates.values())
            and val_better
            and test_better
        )
        promoted = False
        if eligible:
            models_dir = runs / "conveyor_models"
            pending = models_dir / "current.tmp"
            shutil.copyfile(run / "candidate.json", pending)
            pending.replace(models_dir / "current.json")
            promoted = True
        write(run / "assessments.json", trials)
        write(
            run / "summary.json",
            dict(
                complete=True,
                completed_utc=utc(),
                attempts=10 * N,
                selected=selected,
                candidate_sha256=candidate_sha,
                active_sha256=active_sha,
                test_metrics=test_metrics,
                gates=gates,
                eligible=eligible,
                promoted=promoted,
                results={stage: {role: data["summary"] for role, data in group.items()} for stage, group in trials.items()},
            ),
        )
        print("FAST_SOFT COMPLETE", "selected=", selected, "eligible=", eligible, "promoted=", promoted, "gates=", gates, flush=True)
        status = 0
    except Exception:
        problem = traceback.format_exc()
        print(problem, flush=True)
        write(run / "failure.json", dict(utc=utc(), traceback=problem))
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    root, base_model = setup_paths()
    with exclusive(root / "conveyor_models"):
        train(root, base_model)
