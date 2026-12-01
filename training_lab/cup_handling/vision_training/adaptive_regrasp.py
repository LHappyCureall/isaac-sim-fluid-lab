"""Accumulate new dry-grasp training orders; compare frozen policies on paired layouts."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
RADII_MM = (0., 8., 16., 21., 25., 29.)
SIZES = {"train": 12, "validation": 6, "test": 12}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def append(path, row):
    with path.open("a", encoding="utf8") as file:
        file.write(json.dumps(row, allow_nan=False) + "\n")


@contextmanager
def training_lock(root):
    import msvcrt
    with (root / "training.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another adaptive cup round already owns this training directory.") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def lineage(root, signature):
    samples, rounds = [], []
    parent, parent_name = None, "original_contact_retry"
    for path in sorted(root.glob("round_*/complete.json")):
        record = read(path)
        d = path.parent
        if record["signature"] != signature:
            continue
        if digest(d / "training.jsonl") != record["training_sha"] or digest(d / "candidate.json") != record["candidate_sha"]:
            raise ValueError(f"Recorded cup training data or model changed in {d.name}")
        for line in (d / "training.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError("Unexpected split in training history")
            samples.extend(row["training_samples"])
        rounds.append(d.name)
        if record["promoted"]:
            parent, parent_name = read(d / "candidate.json"), d.name
    return samples, rounds, parent, parent_name


def fixture(conditions, seed, index):
    # Balanced magnitudes including undisturbed orders; fresh continuous direction per seed.
    rng = np.random.default_rng([seed, 481])
    theta = rng.uniform(-np.pi, np.pi)
    radius = RADII_MM[index % len(RADII_MM)] / 1000
    return conditions(seed, 20), (radius * np.array([np.cos(theta), np.sin(theta)])).tolist()


def metrics(rows):
    times = [r["physics_s"] for r in rows]
    attempts = [a for r in rows for c in r["cups"].values() for a in c["attempts"]]
    return dict(orders=len(rows), passed=sum(r["passed"] for r in rows),
                tipped=sum(bool(r["knocked"]) for r in rows),
                placed=sum(c["stable"] and c["carry_ok"] and c["final_ok"] for r in rows for c in r["cups"].values()),
                corrected=sum(any(a["adjustment_mm"]) for a in attempts),
                retries=sum(a["retry"] for a in attempts),
                mean_physics_s=round(float(np.mean(times)), 3),
                mean_wall_s=round(float(np.mean([r["wall_s"] for r in rows])), 3))


def better(candidate, parent):
    return candidate["passed"] > parent["passed"] and candidate["tipped"] < parent["tipped"]


def simulate(cell, case, bias, camera, threshold, model, split, role, path):
    start = time.monotonic()
    row = cell.run_order(case, bias, camera, threshold, model, collect=split == "train")
    row.update(split=split, role=role, wall_s=round(time.monotonic()-start, 3))
    append(path, row)
    print(split, case["seed"], role, "pass", row["passed"], "tips", row["knocked"], flush=True)
    return row


def run_round(root, cell, conditions, camera, threshold, signature):
    from regrasp_policy import fit_policy
    prior_samples, history, parent, parent_name = lineage(root, signature)
    k = 1 + max((int(p.name[6:]) for p in root.glob("round_*") if p.is_dir() and p.name[6:].isdigit()), default=0)
    out = root / f"round_{k:06d}"
    out.mkdir()
    seeds = {key: list(range(8600000 + 1000*k + 100*j, 8600000 + 1000*k + 100*j + n))
             for j, (key, n) in enumerate(SIZES.items())}
    save(out / "protocol.json", dict(started_utc=utc(), signature=signature, seeds=seeds, history=history,
         parent=parent_name, prior_samples=len(prior_samples), first_pick_bias_radii_mm=RADII_MM,
         training="original contact retry, first-approach supervised labels only",
         selection="freeze after training; require more passed orders AND fewer tipped orders on both independent splits"))
    training = []
    for i, seed in enumerate(seeds["train"]):
        case, bias = fixture(conditions, seed, i)
        training.append(simulate(cell, case, bias, camera, threshold, None, "train", "collection", out / "training.jsonl"))
    samples = prior_samples + [s for r in training for s in r["training_samples"]]
    candidate = fit_policy(samples)
    save(out / "candidate.json", candidate)
    sha = digest(out / "candidate.json")
    save(out / "freeze.json", dict(utc=utc(), candidate_sha=sha, parent=parent_name))
    groups = {"train": metrics(training)}
    for split in ("validation", "test"):
        rows = {"candidate": [], "parent": []}
        for i, seed in enumerate(seeds[split]):
            case, bias = fixture(conditions, seed, i)
            for role in (("parent","candidate") if i % 2 == 0 else ("candidate","parent")):
                model = candidate if role == "candidate" else parent
                rows[role].append(simulate(cell, case, bias, camera, threshold, model, split, role, out / "paired.jsonl"))
        groups[split] = {role: metrics(data) for role, data in rows.items()}
    if digest(out / "candidate.json") != sha:
        raise ValueError("Frozen candidate changed")
    promoted = all(better(groups[s]["candidate"], groups[s]["parent"]) for s in ("validation", "test"))
    summary = dict(finished_utc=utc(), run=out.name, parent=parent_name, signature=signature, groups=groups,
                   cumulative_samples=len(samples), prior_samples=len(prior_samples), candidate_sha=sha,
                   training_sha=digest(out / "training.jsonl"), paired_sha=digest(out / "paired.jsonl"), promoted=promoted)
    save(out / "complete.pending", summary)
    (out / "complete.pending").replace(out / "complete.json")
    print("COMPLETE", out, "promoted", promoted, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Play the accepted local policy; fallback to original retry.")
    parser.add_argument("--seed", type=int, default=8941210, help="Demo layout; training uses reserved, advancing seeds.")
    parser.add_argument("--headless", action="store_true", help="Run a demo once without a window.")
    args = parser.parse_args()
    sdk = Path(os.environ["ISAAC_PATH"])
    project = HERE.parents[2] if (HERE.parents[2] / "projects/franka_cup_orders").exists() else sdk
    for name in ("franka_cup_cell", "franka_cup_orders", "franka_air_hockey"):
        sys.path.append(str(project / "projects" / name))
    root = sdk / "training_lab/runs/cup_handling/adaptive_regrasp"
    root.mkdir(parents=True, exist_ok=True)
    camera_path = HERE / "models/camera_model.json"
    retry = HERE / "models/retry_model.json"
    jaw_path = project / "projects/franka_cup_cell/policy.json"
    signature = {p.name: digest(p) for p in (Path(__file__), HERE/"regrasp_cell.py", HERE/"regrasp_policy.py",
                 HERE/"cell.py", HERE/"vision.py", camera_path, retry, jaw_path,
                 project/"projects/franka_cup_cell/cup_scene.py", project/"projects/franka_cup_orders/order_scene.py",
                 project/"projects/franka_air_hockey/panda_ik.py")}
    camera, threshold = read(camera_path), read(retry)["threshold_n"]
    from contextlib import nullcontext
    from isaacsim import SimulationApp
    silent = args.headless or not args.demo
    with (nullcontext() if args.demo else training_lock(root)):
        app = SimulationApp({"headless":silent, "width":960, "height":640, "renderer":"RayTracedLighting",
            "extra_args":["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                          "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
        status = 1
        try:
            from cell import conditions
            from regrasp_cell import RegraspCell
            cell = RegraspCell(app, silent, read(jaw_path)["jaw_mm"])
            if args.demo:
                _, _, model, name = lineage(root, signature)
                case, bias = fixture(conditions, args.seed, 4)
                result = cell.run_order(case, bias, camera, threshold, model)
                print("DEMO", name, args.seed, result["passed"], "tips", result["knocked"], flush=True)
                if not silent:
                    while app.is_running():
                        app.update()
                status = 0 if result["passed"] else 2
            else:
                run_round(root, cell, conditions, camera, threshold, signature)
                status = 0
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            app.close(exit_code=status)


if __name__ == "__main__":
    main()
