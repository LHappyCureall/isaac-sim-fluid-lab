"""Metric depth-dome override for curved round stock mistaken for flat-topped boxes."""

import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

from clutter_stock import spec


COLLECTIONS = ("conveyor_outlines_20261203_211914_144909", "conveyor_outlines_20261203_232926_735698")
TRAIN_FEEDS = ("train_a", "train_b", "train_c", "train_d")
DOMED_FAMILIES = {"ball", "egg", "olive", "barrel", "bottle_cap"}


def build_profile(runs):
    """Fit a curved-surface depth relief interval strictly from verified training labels."""
    positives, boxes, hashes = [], [], {}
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
            if len(names) != 44 or len(rows) != 44:
                raise ValueError(f"Incomplete SKU coverage: {path}")
            hashes[path.relative_to(runs).as_posix()] = digest
            for row in rows:
                if not 0 <= row["match_m"] <= .010:
                    raise ValueError(f"Unconfirmed camera label: {path}")
                relief_mm = float(row["shape"][6])
                if not isfinite(relief_mm) or relief_mm < 0:
                    raise ValueError(f"Invalid depth relief: {path}")
                family = row["name"].rsplit("_", 1)[0]
                if family in DOMED_FAMILIES:
                    positives.append(relief_mm)
                elif spec(row["name"])[0] == "box":
                    boxes.append(relief_mm)
    min_pos, max_pos = min(positives), max(positives)
    flat_boxes = [b for b in boxes if b < min_pos]
    upper_boxes = [b for b in boxes if b > max_pos]
    max_flat_box = max(flat_boxes) if flat_boxes else 0.
    min_upper_box = min(upper_boxes) if upper_boxes else float("inf")
    low_mm = round(max(max_flat_box + .65 * (min_pos - max_flat_box), .5), 4)
    high_mm = round(min(max_pos + 2.5, .65 * min_upper_box), 4)
    if not (max_flat_box < low_mm < min_pos and max_pos < high_mm < min_upper_box):
        raise ValueError("Domed round and box depth relief envelopes overlap")
    if any(low_mm <= b <= high_mm for b in boxes):
        raise ValueError("Box training sample falls inside domed relief interval")
    return dict(
        kind="depth_dome_relief_v1",
        min_relief_mm=low_mm,
        max_relief_mm=high_mm,
        training_positive_min_mm=min_pos,
        training_positive_max_mm=max_pos,
        training_flat_box_max_mm=max_flat_box,
        positive_count=len(positives),
        box_count=len(boxes),
        label_sha256=hashes,
    )


def infer_dome_correction(view, kind, height, confidence, profile):
    """Use only station RGB-D depth relief; preserve inherited grasp-height estimate."""
    if profile is None or kind != "box" or not view.get("shape"):
        return kind, height, confidence
    if profile["kind"] != "depth_dome_relief_v1":
        raise ValueError(f"Unknown dome refinement: {profile['kind']}")
    relief_mm = float(view["shape"][6])
    if isfinite(relief_mm) and profile["min_relief_mm"] <= relief_mm <= profile["max_relief_mm"]:
        margin = min(relief_mm - profile["min_relief_mm"], profile["max_relief_mm"] - relief_mm)
        score = min(1., max(.5, .5 + .5 * margin / 2.0))
        return "round", height, float(score)
    return kind, height, confidence
