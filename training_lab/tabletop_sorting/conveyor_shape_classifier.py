"""Fit a conveyor RGB-D nearest-neighbor bank using labeled physical observations."""
from collections import Counter

import numpy as np

from clutter_stock import STOCK
from clutter_vision import infer
from conveyor_general_stock import EXTRA_STOCK


CATALOG = {**STOCK, **EXTRA_STOCK}
SCALE_FLOOR = np.array([.025, .065, .15, .04, .025, .20, 1.5])
# Feature order is the seven entries returned by clutter_vision.silhouette.
FEATURE_WEIGHTS = {
    "uniform": np.ones(7),
    "contour": np.array([1.45, 1.15, 1., 1.45, 1.25, .85, .60]),
    "outline_depth": np.array([1.4, .9, .65, 1.1, 1.4, .85, 1.25]),
}


def _features(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (7,) or not np.isfinite(vector).all():
        raise ValueError("Expected seven finite RGB-D features")
    return vector


def _coverage(rows, stage, limit):
    counts = Counter()
    for row in rows:
        name = row["name"]
        if name not in CATALOG:
            raise ValueError(f"Unknown {stage} SKU: {name}")
        _features(row["shape"])
        if not 0 <= row["match_m"] <= .010:
            raise ValueError(f"Unverified camera/body association in {stage}: {name}")
        if row.get("bin", CATALOG[name][0]) != CATALOG[name][0]:
            raise ValueError(f"Reference bin mismatch in {stage}: {name}")
        counts[name] += 1
    missing = sorted(CATALOG.keys() - counts.keys())
    excess = sorted(name for name, n in counts.items() if n > limit)
    if missing or excess:
        raise ValueError(f"Invalid {stage} SKU coverage: missing={missing}, too many={excess}")
    return counts


def _score(model, observations):
    matrix = np.array([r["shape"] for r in model["training"]])
    groups = {name: {"correct": 0, "total": 0} for name in ("original_36", "added_8")}
    mistakes = []
    errors = []
    for row in observations:
        name = row["name"]
        prediction, height, _ = infer(row, model, matrix)
        expected, _, _, reference_height = CATALOG[name]
        errors.append(abs(height - reference_height))
        group = groups["original_36" if name in STOCK else "added_8"]
        group["total"] += 1
        group["correct"] += int(prediction == expected)
        if prediction != expected:
            mistakes.append({"name": name, "expected": expected, "predicted": prediction})
    return dict(correct=len(observations) - len(mistakes), total=len(observations),
                groups=groups, height_mae_mm=float(np.mean(errors)), mistakes=mistakes)


def fit_calibrated(old_vision, train_rows, val_rows):
    """Fit features on two physical feeds, then select settings on a third."""
    if train_rows is val_rows:
        raise ValueError("Training and calibration require separate observations")
    train_rows, val_rows = list(train_rows), list(val_rows)
    training_coverage = _coverage(train_rows, "training", 2)
    _coverage(val_rows, "calibration", 1)

    old_bank = old_vision["training"]
    if (not isinstance(old_vision["k"], int) or isinstance(old_vision["k"], bool)
            or not 1 <= old_vision["k"] <= len(old_bank)
            or np.any(_features(old_vision["scale"]) <= 0)):
        raise ValueError("Invalid incumbent k or scale")
    for row in old_bank:
        _features(row["shape"])
        if (row["bin"] not in ("round", "box") or not np.isfinite(row["height_mm"])
                or row["height_mm"] <= 0):
            raise ValueError("Invalid incumbent bin or physical height")
    learned = [dict(shape=_features(row["shape"]).tolist(), bin=CATALOG[row["name"]][0],
                    height_mm=CATALOG[row["name"]][3]) for row in train_rows]
    candidates = []
    best_key = None
    for bank_name, bank in (("previous_plus_new", old_bank + learned), ("new_only", learned)):
        rows = list({(tuple(r["shape"]), r["bin"], r["height_mm"]): r for r in bank}.values())
        base_scale = np.maximum(np.std([r["shape"] for r in rows], axis=0), SCALE_FLOOR)
        for metric, weights in FEATURE_WEIGHTS.items():
            scale = (base_scale / weights).tolist()
            for k in (1, 3, 5, 7):
                vision = dict(training=rows, scale=scale, k=k)
                scores = _score(vision, val_rows)
                weakest_group = min(g["correct"] / g["total"] for g in scores["groups"].values())
                key = (scores["correct"], weakest_group, -scores["height_mae_mm"])
                settings = dict(bank=bank_name, metric=metric, k=k, prototypes=len(rows))
                candidates.append(dict(**settings, correct=scores["correct"],
                                       weakest_group_accuracy=weakest_group,
                                       height_mae_mm=scores["height_mae_mm"]))
                if best_key is None or key > best_key:
                    best_key = key
                    selected, best_vision, best_scores = settings, vision, scores
    diagnostics = dict(
        selection_data="camera validation only",
        selection_order=["most correct", "higher minimum group accuracy", "lower height MAE (mm)", "first in grid"],
        training_coverage=dict(sorted(training_coverage.items())), training_observations=len(train_rows),
        calibration_observations=len(val_rows), incumbent=_score(old_vision, val_rows),
        selected=selected, candidate=best_scores, settings=candidates,
    )
    return best_vision, diagnostics
