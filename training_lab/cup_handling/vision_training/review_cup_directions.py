"""Check completed per-cup runs and export a compact report without order data."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from adaptive_regrasp import digest, read
from train_cup_directions import fixtures, summarize


def require(ok, message):
    if not ok:
        raise ValueError(message)


def review(out):
    summary = read(out / "complete.json")
    plan = read(out / "protocol.json")
    freeze = read(out / "freeze.json")
    chosen = read(out / "selection.json")
    model = read(out / "candidate.json")
    expected_plan = fixtures(int(out.name.split("_")[1]))
    require(plan["schedule"] == expected_plan, "Schedule changed")
    require(plan["started_utc"] <= freeze["utc"] <= chosen["utc"] <= summary["finished_utc"], "Freeze order")
    require(freeze["candidate_sha"] == summary["candidate_sha"] == digest(out / "candidate.json"),
            "Candidate fingerprint mismatch")
    require(freeze["parent_sha"] == summary["parent_sha"] == plan["parent_sha"], "Parent mismatch")
    seen = set()
    groups = {}
    corrected = defaultdict(list)
    per_cup = defaultdict(lambda: Counter())
    for split, layouts in expected_plan.items():
        planned = {v["seed"]: v for v in layouts}
        require(not (seen & planned.keys()), "Seed reused across splits")
        seen.update(planned)
        roles = ["collection"] if split == "train" else ["candidate", "parent"]
        if split == "test":
            roles.append("contact")
        path = out / (split + ".jsonl")
        require(digest(path) == summary[split + "_sha"], "Journal fingerprint mismatch")
        rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
        require(Counter((r["seed"], r["role"]) for r in rows) ==
                Counter((seed, role) for seed in planned for role in roles), "Missing or duplicate trial")
        paired = {}
        for row in rows:
            item = planned[row["seed"]]
            require(row["split"] == split and row["first_pick_offsets_mm"] == item["offsets_mm"]
                    and row["radius_mm"] == item["radius_mm"], "Wrong condition")
            require(not row["training_samples"] or split == "train", "Holdout labels in training")
            vectors = list(row["first_pick_offsets_mm"].values())
            for v in vectors:
                require(abs(math.hypot(*v) - item["radius_mm"]) < 1e-8, "Radius mismatch")
            for a, b in combinations(vectors, 2):
                require(np.dot(a, b) <= .5 * item["radius_mm"]**2 + 1e-8, "Headings too close")
            pair = (row["layout"], row["sequence"], row["initial_xy"])
            ref = paired.setdefault(row["seed"], pair)
            require(pair[:2] == ref[:2] and all(np.allclose(pair[2][c], ref[2][c], atol=1.e-5, rtol=0)
                                                for c in "ABC"), "Initial states differ")
            require(len(row["sequence"]) == 3 and set(row["sequence"]) == set("ABC"), "Three-cup order expected")
            checked = []
            for cup, data in row["cups"].items():
                require(data["carry_ok"] == (data["bilateral_fraction"] >= .8 and data["min_lift_mm"] >= 50),
                        "Carry check mismatch")
                require(not data["final_ok"] or data["slot_error_mm"] <= 8.00001, "Outside slot")
                passed = data["carry_ok"] and data["stable"] and data["final_ok"]
                checked.append(passed)
                first = data["attempts"][0]
                require(not first["retry"] and all(a["retry"] for a in data["attempts"][1:]), "Attempt order")
                before = np.array(first["before_xy_mm"])
                after = np.array(first["after_xy_mm"])
                adjustment = np.array(first["adjustment_mm"])
                require(np.isfinite([before, after, adjustment]).all(), "Non-finite measurement")
                require(np.linalg.norm(adjustment) <= 34.00001, "Out of range correction")
                if split == "test":
                    key = row["role"]
                    per_cup[key][cup] += int(passed)
                    if any(adjustment):
                        corrected[key].append((float(np.linalg.norm(before)), float(np.linalg.norm(after)),
                                               bool(before @ adjustment > 0)))
            require(row["passed"] == (len(checked) == 3 and all(checked) and not row["knocked"]), "Order mismatch")
        by_role = {r: summarize([x for x in rows if x["role"] == r]) for r in roles}
        groups[split] = by_role["collection"] if split == "train" else by_role
        require(groups[split] == summary["groups"][split], "Aggregation mismatch")
    def gain(split):
        c, p = (groups[split][r] for r in ("candidate", "parent"))
        return c["passed"] > p["passed"] and c["tipped"] < p["tipped"]
    require(chosen["validation_favors_candidate"] == gain("validation"), "Validation selection mismatch")
    require(summary["promoted"] == (gain("validation") and gain("test")), "Release rule mismatch")
    details = {r: dict(placed_by_cup={n: per_cup[r][n] for n in "ABC"},
                       corrected=len(corrected[r]), pointed_toward_actual_cup=sum(x[2] for x in corrected[r]),
                       corrected_mean_before_mm=round(float(np.mean([x[0] for x in corrected[r]])), 3)
                           if corrected[r] else None,
                       corrected_mean_after_mm=round(float(np.mean([x[1] for x in corrected[r]])), 3)
                           if corrected[r] else None) for r in ("contact", "parent", "candidate")}
    return dict(protocol="three_cup_independent_directions_v1", run=out.name, finished_utc=summary["finished_utc"],
                simulations=sum(g["orders"] for s in ("validation", "test") for g in groups[s].values()) +
                            groups["train"]["orders"],
                distinct_layouts=len(seen), minimum_heading_separation_deg=60, radii_mm=[8, 16, 21, 25, 29],
                parent_sha=summary["parent_sha"], candidate_sha=summary["candidate_sha"],
                train_samples=summary["training_samples"], prior_samples=summary["prior_samples"],
                candidate_threshold_mm=model["threshold_mm"], groups=groups, heldout_first_approach=details,
                promoted=summary["promoted"])


def plot_example(out, output):
    """Plot measured gripper positions in the first 25 mm test order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    report = read(out / "reviewed.json")
    role = "candidate" if report["promoted"] else "parent"
    entries = [json.loads(line) for line in (out / "test.jsonl").read_text("utf8").splitlines()]
    row = next(r for r in entries if r["role"] == role and r["radius_mm"] == 25)
    colors = ["#cc4d42", "#208260", "#316ac0"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.45))
    fig.patch.set_facecolor("#ffffff")
    for ax, name, color in zip(axes, "ABC", colors):
        ax.set_aspect("equal")
        ax.set(xlim=(-32, 32), ylim=(-32, 32), xticks=[-25, 0, 25], yticks=[-25, 0, 25])
        ax.grid(color="#e5ebef", linewidth=.8)
        ax.axvline(0, color="#bcc8ce", lw=.8)
        ax.axhline(0, color="#bcc8ce", lw=.8)
        for spine in ax.spines.values():
            spine.set_color("#d0dade")
        ax.scatter(0, 0, marker="+", s=160, c="#273a48", lw=1.6, zorder=3)
        if name not in row["cups"]:
            ax.set_title("Cup " + name + "  |  no grasp")
            continue
        first = row["cups"][name]["attempts"][0]
        start = -np.asarray(first["before_xy_mm"])
        end = -np.asarray(first["after_xy_mm"])
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2,
                    mutation_scale=12, shrinkA=4, shrinkB=4))
        ax.scatter(*start, s=65, facecolors="white", edgecolors=color, lw=2, zorder=4)
        ax.scatter(*end, s=32, c=color, zorder=5)
        ax.set_title(f"Cup {name}   |   {np.linalg.norm(start):.1f} → {np.linalg.norm(end):.1f} mm",
                     fontsize=11, weight="semibold", pad=10, color=color)
        ax.set_xlabel("X (mm)")
    axes[0].set_ylabel("Y (mm)")
    fig.suptitle("Three directions in one order", fontsize=21, weight="bold", y=.975, color="#203340")
    fig.text(.5, .86, f"Measured gripper centre relative to each cup  ·  25 mm injected offset  ·  {role} policy",
             ha="center", fontsize=10, color="#455967")
    labels = [(True, "o", "Before correction"), (False, "o", "After correction"), (False, "+", "Cup centre")]
    handles = [Line2D([], [], marker=m, linestyle="", markeredgecolor="#273a48",
                     markerfacecolor="white" if empty else "#273a48", markersize=8, label=l)
               for empty, m, l in labels]
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=3, bbox_to_anchor=(.5, .01))
    fig.subplots_adjust(left=.075, right=.98, bottom=.22, top=.73, wspace=.24)
    fig.savefig(output, dpi=150, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--figure", type=Path, help="Optional PNG from one held-out 25 mm order.")
    args = parser.parse_args()
    result = review(args.directory)
    output = args.directory / "reviewed.json"
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output.exists():
        require(output.read_text("utf8") == encoded, "Existing report differs")
    else:
        with output.open("x", encoding="utf8") as stream:
            stream.write(encoded)
    if args.figure:
        plot_example(args.directory, args.figure)
    print(output)
