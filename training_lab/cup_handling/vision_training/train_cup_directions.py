"""Train and compare per-cup RGB corrections on three-cup PhysX orders."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import time

import numpy as np

from adaptive_regrasp import append, better, digest, metrics, read, save, training_lock, utc
from regrasp_policy import fit_policy

HERE = Path(__file__).resolve().parent
RADII = (8, 16, 21, 25, 29)
SIZES = {"train": 10, "validation": 5, "test": 10}


def offsets(seed, radius):
    rng = np.random.default_rng([seed, 331])
    while True:
        angles = rng.uniform(0, 2 * np.pi, 3)
        gaps = np.diff(np.r_[np.sort(angles), np.min(angles) + 2 * np.pi])
        if gaps.min() >= np.pi / 3:
            return {n: (radius * np.array([np.cos(a), np.sin(a)])).tolist()
                    for n, a in zip("ABC", angles)}


def fixtures(round_id):
    plan = {}
    for j, (split, count) in enumerate(SIZES.items()):
        base = 2602120000000 + round_id * 1000 + 100 * j
        rng = np.random.default_rng([base, 84])
        radii = np.concatenate([rng.permutation(RADII) for _ in range(count // len(RADII))])
        plan[split] = [{"seed": base + i, "radius_mm": int(radius),
                        "offsets_mm": offsets(base + i, radius)} for i, radius in enumerate(radii)]
    return plan


def here_signature(project, camera, retry, jaw, parent):
    local = [Path(__file__), HERE/"directional_cell.py", HERE/"adaptive_regrasp.py",
             HERE/"regrasp_policy.py", HERE/"regrasp_cell.py", HERE/"cell.py", HERE/"vision.py",
             camera, retry, jaw, parent]
    deps = ["franka_air_hockey/panda_ik.py", "franka_cup_orders/order_scene.py",
            "franka_cup_cell/cup_scene.py"]
    return {p.name: digest(p) for p in local + [project/"projects"/name for name in deps]}


def history(root, signature, original):
    samples = []
    parent = original
    for p in sorted(root.glob("round_*/complete.json")):
        record = read(p)
        if record["signature"] != signature:
            continue
        train = p.parent / "train.jsonl"
        model = p.parent / "candidate.json"
        if digest(train) != record["train_sha"] or digest(model) != record["candidate_sha"]:
            raise ValueError("Training history changed: " + p.parent.name)
        import json
        rows = [json.loads(line) for line in train.read_text("utf8").splitlines()]
        if len(rows) != SIZES["train"] or any(r["split"] != "train" for r in rows):
            raise ValueError("Invalid training split in " + p.parent.name)
        samples.extend(s for r in rows for s in r["training_samples"])
        if record["promoted"]:
            parent = model
    return samples, parent


def summarize(rows):
    result = metrics(rows)
    before, after = [], []
    improved = same_order = 0
    for row in rows:
        improving = 0
        for cup in row["cups"].values():
            first = cup["attempts"][0]
            b = float(np.linalg.norm(first["before_xy_mm"]))
            a = float(np.linalg.norm(first["after_xy_mm"]))
            before.append(b)
            after.append(a)
            if a < b and np.dot(first["adjustment_mm"], first["before_xy_mm"]) > 0:
                improving += 1
        improved += improving
        same_order += improving == 3
    result.update(first_grasps=len(before), mean_before_mm=round(float(np.mean(before)), 3),
                  mean_after_mm=round(float(np.mean(after)), 3), improved_first_grasps=improved,
                  orders_all_three_improved=same_order)
    return result


def execute(cell, conditions, layout, camera, threshold, model, split, role, out):
    start = time.monotonic()
    row = cell.run_directions(conditions(layout["seed"], 20), layout["offsets_mm"], camera,
                              threshold, model, collect=split == "train")
    row.update(split=split, role=role, radius_mm=layout["radius_mm"],
               wall_s=round(time.monotonic() - start, 3))
    append(out / (split + ".jsonl"), row)
    print(split, row["seed"], role, "pass", row["passed"], "tipped", row["knocked"], flush=True)
    return row


def run(root, signature, cell, conditions, camera, threshold, original):
    prior, parent_path = history(root, signature, original)
    index = 1 + max((int(p.name[6:]) for p in root.glob("round_*") if p.name[6:].isdigit()), default=0)
    out = root / f"round_{index:06d}"
    out.mkdir()
    plan = fixtures(index)
    save(out/"protocol.json", dict(started_utc=utc(), schedule=plan, signature=signature,
         parent_sha=digest(parent_path), prior_train_samples=len(prior),
         selection="Promote only if more fully passed and fewer tipped orders vs parent on BOTH splits.",
         control="contact retry only on test; original three-cup scene. Distinct first-approach headings >=60 degrees."))
    parent = read(parent_path)
    training = [execute(cell, conditions, layout, camera, threshold, None,
                        "train", "collection", out) for layout in plan["train"]]
    samples = prior + [s for row in training for s in row["training_samples"]]
    candidate = fit_policy(samples)
    save(out/"candidate.json", candidate)
    frozen = digest(out/"candidate.json")
    save(out/"freeze.json", dict(utc=utc(), candidate_sha=frozen, parent_sha=digest(parent_path)))
    policies = dict(parent=parent, candidate=candidate, contact=None)
    groups = {"train": summarize(training)}
    for split in ("validation", "test"):
        if digest(out/"candidate.json") != frozen:
            raise ValueError("Candidate changed after freeze")
        roles = ["candidate", "parent"] if split == "validation" else ["contact", "parent", "candidate"]
        entries = defaultdict(list)
        for i, layout in enumerate(plan[split]):
            k = i % len(roles)
            for role in roles[k:] + roles[:k]:
                entries[role].append(execute(cell, conditions, layout, camera, threshold,
                                             policies[role], split, role, out))
        groups[split] = {role: summarize(rows) for role, rows in entries.items()}
        if split == "validation":
            save(out/"selection.json", dict(utc=utc(), validation_favors_candidate=better(
                groups[split]["candidate"], groups[split]["parent"])))
    promoted = all(better(groups[s]["candidate"], groups[s]["parent"]) for s in ("validation", "test"))
    if digest(out/"candidate.json") != frozen or digest(parent_path) != read(out/"freeze.json")["parent_sha"]:
        raise ValueError("Frozen policy changed")
    summary = dict(run=out.name, finished_utc=utc(), signature=signature,
                   candidate_sha=frozen, parent_sha=digest(parent_path), groups=groups, promoted=promoted,
                   train_sha=digest(out/"train.jsonl"), validation_sha=digest(out/"validation.jsonl"),
                   test_sha=digest(out/"test.jsonl"), prior_samples=len(prior), training_samples=len(samples))
    save(out/"complete.pending", summary)
    (out/"complete.pending").replace(out/"complete.json")
    print("COMPLETE", out, "promoted", promoted, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Show a three-direction order with the accepted model.")
    parser.add_argument("--seed", type=int, default=4289342, help="Demo only.")
    args = parser.parse_args()
    sdk = Path(os.environ["ISAAC_PATH"])
    project = HERE.parents[2] if (HERE.parents[2]/"projects/franka_cup_orders").is_dir() else sdk
    for name in ("franka_cup_cell", "franka_cup_orders", "franka_air_hockey"):
        sys.path.append(str(project/"projects"/name))
    root = sdk/"training_lab/runs/cup_handling/independent_directions"
    root.mkdir(parents=True, exist_ok=True)
    camera = HERE/"models/camera_model.json"
    retry = HERE/"models/retry_model.json"
    jaw = project/"projects/franka_cup_cell/policy.json"
    original = HERE/"models/regrasp_candidate_20261202.json"
    signature = here_signature(project, camera, retry, jaw, original)
    from contextlib import nullcontext
    from isaacsim import SimulationApp
    with (nullcontext() if args.demo else training_lock(root)):
        app = SimulationApp({"headless": not args.demo, "width": 960, "height": 640, "renderer": "RayTracedLighting",
            "extra_args": ["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                           "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        status = 1
        try:
            from cell import conditions
            from directional_cell import DirectionalCell
            cell = DirectionalCell(app, not args.demo, read(jaw)["jaw_mm"])
            model = read(camera)
            threshold = read(retry)["threshold_n"]
            if args.demo:
                _, accepted = history(root, signature, original)
                from random_cups_demo import play_orders
                case = conditions(args.seed, 20)
                case["offsets_mm"] = offsets(args.seed, 25)
                play_orders(app, cell, case, model, threshold, read(accepted), accepted.name)
            else:
                run(root, signature, cell, conditions, model, threshold, original)
            status = 0
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            app.close(exit_code=status)


if __name__ == "__main__":
    main()
