"""PhysX conveyor calibration with balanced catalog orders and held-out geometries."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

from incremental_sorting import sha, write
from run_conveyor_sorting import default_model


PROFILES = {
    "moderate": {
        "conveyor_return": {"standby_xyz_m": [.350, -.127, .290], "cross_s": .62, "approach_s": .46},
        "conveyor_delivery": {"thick_box_threshold_m": .024, "thick_box_release_y_m": .043,
                              "thin_round_z_offset_m": .002, "lane_scale": 1., "thin_round_close_s": .36},
    },
    "earlier": {
        "conveyor_return": {"standby_xyz_m": [.360, -.129, .285], "cross_s": .60, "approach_s": .42},
        "conveyor_delivery": {"thick_box_threshold_m": .024, "thick_box_release_y_m": .040,
                              "thin_round_z_offset_m": .0035, "lane_scale": .90, "thin_round_close_s": .38},
    },
}
STREAMS = {"development": 36, "validation": 36, "test_a": 36, "test_b": 36, "transfer": 8}
SOURCES = ("train_conveyor_sorting.py", "conveyor_general_training.py", "conveyor_general_stock.py",
           "run_conveyor_sorting.py", "conveyor_sorting_scene.py", "clutter_scene.py", "clutter_stock.py",
           "sort_scene.py", "run_sorting.py", "clutter_trials.py", "clutter_vision.py", "sort_vision.py",
           "clutter_incremental_policy.py", "incremental_sorting.py")


def utc():
    return datetime.now(timezone.utc).isoformat()


def failures(row):
    checks = {
        "not_classified": row["predicted"] != row["expected"],
        "not_single_lift": not row["lifted_alone"],
        "no_dynamic_release": not row["dynamic"],
        "not_settled": not row["target_settled"],
        "not_in_correct_bin": row["final_bin"] != row["expected"],
        "multiple_lifts": row["multi_lift"],
        "return_contact": row.get("return_finger_contact", False),
        "camera_fallback": row["perception"]["camera_fallbacks"] > 0,
    }
    return [label for label, failed in checks.items() if failed]


def check_order(folder, summary, seed, checkpoint, recipes, count):
    # Hash admission metadata using the same wire format as the live feeder.
    supply = list(recipes(seed, count))
    if (len(supply) != count or [seq for seq, _ in supply] != list(range(1, count + 1))
            or len({recipe[0] for _, recipe in supply}) != count):
        raise ValueError(f"Expected one physical instance per distinct fixture SKU: {folder}")
    digest = sha256()
    for entry in supply:
        digest.update(json.dumps(entry).encode("ascii"))
    if (not summary["finished"] or summary["seed"] != seed or summary["supply_sha256"] != digest.hexdigest()
            or summary["model_sha256"] != sha(checkpoint)
            or not summary["pieces"] == summary["admitted"] == summary["requested"] == count):
        raise ValueError(f"Missing or mismatched physical stream in {folder}")
    rows = sorted((json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()),
                  key=lambda row: row["source_sequence"])
    if [(r["source_sequence"], r["name"]) for r in rows] != [(i, recipe[0]) for i, recipe in supply]:
        raise ValueError(f"Per-piece evidence and actual admission do not match in {folder}")
    counts = Counter()
    issues = []
    by_sku = {}
    for row in rows:
        ok = row["expected"] == row["final_bin"]
        strict = (ok and row["predicted"] == row["expected"] and row["dynamic"]
                  and row["target_settled"] and row["lifted_alone"])
        if (ok, bool(strict)) != (row["correct"], row["strict"]):
            raise ValueError(f"Incorrect final grade for {row['name']} in {folder}")
        counts.update(dict(correct=ok, strict=strict, classified=row["predicted"] == row["expected"],
                           detected=row["predicted"] is not None, single_lifts=row["lifted_alone"],
                           wrong=row["final_bin"] is not None and not ok, multi_lifts=row["multi_lift"]))
        by_sku[row["name"]] = dict(correct=ok, strict=bool(strict), detected=row["predicted"] is not None)
        why = failures(row)
        if why:
            issues.append(dict(sequence=row["source_sequence"], sku=row["name"], reasons=why))
    if any(summary[k] != v for k, v in counts.items()):
        raise ValueError(f"Aggregate differs from per-piece grades in {folder}")
    for key in ("physics_s", "wall_s"):
        if not math.isfinite(summary[key]) or summary[key] <= 0:
            raise ValueError(f"Invalid duration {key} in {folder}")
    return dict(summary=summary, by_sku=by_sku, failures=issues)


def rates(group):
    physics_s = sum(o["summary"]["physics_s"] for o in group)
    wall_s = sum(o["summary"]["wall_s"] for o in group)
    sums = {k: sum(o["summary"][k] for o in group) for k in (
        "pieces", "detected", "classified", "single_lifts", "correct", "strict", "wrong", "multi_lifts")}
    return dict(**sums, physics_s=physics_s, wall_s=wall_s,
                correct_per_sim_min=60*sums["correct"]/physics_s,
                correct_per_wall_min=60*sums["correct"]/wall_s)


def clear(summary):
    travel = summary["travel"]
    return (summary["wrong"] == summary["multi_lifts"] == summary["perception"]["camera_fallbacks"]
            == travel["contact_picks"] == 0 and travel["observed"] == summary["pieces"]
            and 0 <= travel["max_idle_error_m"] <= .015)


def gate(pair):
    candidate = pair["candidate"]["summary"]
    base = pair["active"]["summary"]
    n = candidate["pieces"]
    return {
        "all_strict": all(candidate[k] == n for k in ("strict", "correct", "classified", "detected", "single_lifts")),
        "clear": clear(candidate),
        "faster": candidate["correct"] / candidate["physics_s"] >= 1.03 * base["correct"] / base["physics_s"],
    }


def train_general(rig, runs, models, base, seed, order):
    """Called by the normal train launcher while it owns the exclusive conveyor model lock."""
    from conveyor_general_stock import catalog_recipes, transfer_recipes
    seeds = {split: seed+i for i, split in enumerate(STREAMS)}
    for manifest in runs.glob("conveyor_*/protocol.json"):
        previous = json.loads(manifest.read_bytes()).get("seeds", {})
        prior = previous.values() if isinstance(previous, dict) else previous
        if set(prior).intersection(seeds.values()):
            raise ValueError(f"Supply seed already used by {manifest.parent.name}; omit --seed for new orders")
    directory = runs / ("conveyor_general_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    baseline = directory / "active.json"
    shutil.copyfile(default_model(runs, base), baseline)
    parent = json.loads(baseline.read_bytes())
    hashes = {name: sha(Path(__file__).with_name(name)) for name in SOURCES}
    write(directory / "protocol.json", dict(
        created_utc=utc(), seeds=seeds, stream_sizes=STREAMS, physical_attempts=304, profiles=PROFILES,
        sources=hashes, active_sha256=sha(baseline), promotion_sim_throughput_ratio=1.03,
        selection="Development only: clear motion, strict count, correct count, solo lifts, correct/sim minute.",
        gate="Each paired validation, catalog test and transfer order: every candidate piece strict; zero wrong, multi-lifts, return contacts or camera fallbacks; maximum idle error 15 mm. At least 3% more correct per simulation minute.",
        evaluation="One catalog fixture per seed visits all 36 stock variants once. Transfer uses four held-out families in two sizes. Only the development order selects parameters. Each paired stream must match the full expected admission hash and per-piece SKU order.",
    ))
    print("GENERAL CONVEYOR ROUND", directory, flush=True)
    trials = {}

    def execute(split, roles):
        recipes = transfer_recipes if split == "transfer" else catalog_recipes
        group = {}
        for role in roles:
            folder = split + "_" + role
            checkpoint = directory / (role + ".json")
            summary, _ = order(rig, directory, folder, seeds[split], STREAMS[split], checkpoint, recipes_fn=recipes)
            group[role] = check_order(directory / folder, summary, seeds[split], checkpoint, recipes, STREAMS[split])
        trials[split] = group

    for name, settings in PROFILES.items():
        write(directory / (name + ".json"), dict(parent, **settings))
    execute("development", PROFILES)

    def rank(name):
        s = trials["development"][name]["summary"]
        return clear(s), s["strict"], s["correct"], s["single_lifts"], s["correct"] / s["physics_s"]

    selected = max(PROFILES, key=rank)
    candidate = directory / "candidate.json"
    shutil.copyfile(directory / (selected + ".json"), candidate)
    frozen = sha(candidate)
    write(directory / "freeze.json", dict(frozen_utc=utc(), selected=selected, candidate_sha256=frozen,
          development={k: v["summary"] for k, v in trials["development"].items()}))
    for i, split in enumerate(("validation", "test_a", "test_b", "transfer")):
        execute(split, ("active", "candidate") if i % 2 == 0 else ("candidate", "active"))
    if sha(candidate) != frozen or sha(default_model(runs, base)) != sha(baseline):
        raise RuntimeError("An active or candidate checkpoint changed during the round")
    if any(sha(Path(__file__).with_name(name)) != digest for name, digest in hashes.items()):
        raise RuntimeError("Runtime source changed during the round")
    gates = {k: gate(v) for k, v in trials.items() if k != "development"}
    promote = all(all(flags.values()) for flags in gates.values())
    groups = {"validation": ["validation"], "catalog_test": ["test_a", "test_b"], "transfer": ["transfer"]}
    metrics = {k: {r: rates([trials[s][r] for s in splits]) for r in ("active", "candidate")}
               for k, splits in groups.items()}
    write(directory / "assessments.json", trials)
    if promote:
        pending = models / "current.tmp"
        shutil.copyfile(candidate, pending)
        pending.replace(models / "current.json")
    write(directory / "summary.json", dict(completed_utc=utc(), attempts=304, metrics=metrics,
          selected=selected, gates=gates, promoted=promote, candidate_sha256=frozen,
          active_sha256=sha(default_model(runs, base))))
    print("GENERAL CONVEYOR COMPLETE", directory, gates, "promoted", promote, flush=True)
