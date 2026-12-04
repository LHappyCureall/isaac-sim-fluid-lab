"""Metric RGB-D override for small-barrel silhouettes mistaken for angular stock."""

import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from clutter_stock import spec


COLLECTIONS = ("conveyor_outlines_20261203_211914_144909", "conveyor_outlines_20261203_232926_735698")
BELT_Z_M = .118
TRAIN_FEEDS = ("train_a", "train_b", "train_c", "train_d")


def dimensions(z_m, outline):
    # Height over the belt and the two sides of the minimum-area image rectangle.
    result = ((z_m - BELT_Z_M) * 1000., outline[1], outline[2])
    if not all(isfinite(x) and x > 0 for x in result):
        raise ValueError("Invalid metric silhouette dimensions")
    return result


def distance(value, center, radii):
    return max(abs(x - c) / r for x, c, r in zip(value, center, radii, strict=True))


def build_profile(runs, parent_model):
    """Fit a barrel envelope from verified training labels; cap its extent using angular examples."""
    positives, boxes, hashes = [], [], {}
    if not parent_model["vision"].get("refined"):
        raise ValueError("Barrel rescue needs the parent's metric-outline camera")
    for collection in COLLECTIONS:
        folder = Path(runs) / collection
        summary = json.loads((folder / "summary.json").read_bytes())
        if not summary["complete"]:
            raise ValueError(f"Incomplete training capture: {collection}")
        for feed in TRAIN_FEEDS:
            path = folder / feed / "labels.jsonl"
            raw = path.read_bytes()
            digest = sha256(raw).hexdigest()
            if digest != summary["labels"][feed]["sha256"]:
                raise ValueError(f"Training labels changed: {path}")
            rows = [json.loads(line) for line in raw.splitlines()]
            names = {row["name"] for row in rows}
            if len(names) != 44 or len(rows) != 44 or "barrel_small" not in names:
                raise ValueError(f"Incomplete SKU coverage: {path}")
            hashes[path.relative_to(runs).as_posix()] = digest
            for row in rows:
                if not 0 <= row["match_m"] <= .010:
                    raise ValueError(f"Unconfirmed camera label: {path}")
                value = dimensions(row["z"], row["shape_extra_v1"])
                if row["name"] == "barrel_small":
                    positives.append(value)
                elif spec(row["name"])[0] == "box":
                    boxes.append(value)
    center = [median(axis) for axis in zip(*positives)]
    # At this camera distance one silhouette pixel is roughly 1.3 mm across.
    # Add depth and contour tolerances to the observed positive spread.
    radii = [max(abs(x-c) for x in axis) + pad for axis, c, pad in
             zip(zip(*positives), center, (.45, 1.4, 1.4), strict=True)]
    nearest_box = min(distance(v, center, radii) for v in boxes)
    radius = min(1., .8 * nearest_box)
    if any(distance(v, center, radii) > radius for v in positives):
        raise ValueError("Small barrel and box training envelopes overlap")
    return dict(kind="metric_small_barrel_v1", center_mm=center, radii_mm=radii,
                max_distance=radius, nearest_training_box=nearest_box,
                positive_count=len(positives), box_count=len(boxes), label_sha256=hashes)


def infer_correction(view, kind, height, confidence, profile):
    """Use only station measurements; the inherited grasp-height estimate is preserved."""
    if profile is None or kind != "box" or view.get("shape_extra_v1") is None:
        return kind, height, confidence
    if profile["kind"] != "metric_small_barrel_v1":
        raise ValueError(f"Unknown barrel refinement: {profile['kind']}")
    value = dimensions(view["z"], view["shape_extra_v1"])
    d = distance(value, profile["center_mm"], profile["radii_mm"])
    if d <= profile["max_distance"]:
        # The corrected score measures separation from the nearest negative support.
        return "round", height, 1. - d / profile["nearest_training_box"]
    return kind, height, confidence
