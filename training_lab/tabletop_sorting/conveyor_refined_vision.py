"""Confidence-gated nearest-neighbor contour classification for RGB-D pickups."""
from itertools import product

import numpy as np


REFERENCE_Z_M = .118
FLOORS_8 = np.array([.025, .065, .15, .04, .025, .20, 1.5, 1.0])
FLOORS_17 = np.r_[FLOORS_8, [40., 1., 1.], np.full(6, .0015)]
CONTOUR = np.array([1.45, 1.15, 1., 1.45, 1.25, .85, .60])


def _prediction(bank, observed):
    prototypes = np.asarray(bank["prototypes"])
    distance = np.linalg.norm((prototypes - observed) / bank["scale"], axis=1)
    round_mask = np.asarray(bank["round_labels"])
    # Average the nearest one or two distances per class (equal class prior).
    n = bank["neighbors"]
    distances = [np.partition(distance[mask], n-1)[:n].mean() for mask in (round_mask, ~round_mask)]
    dr, db = distances
    return ("round" if dr < db else "box", float(abs(dr - db) / max(dr + db, 1e-12)),
            float(distance.min()))


def _gate(bank, pred, margin, distance):
    return margin >= bank["min_margin"] and distance <= bank["max_distance"]


def infer_refined(view, model, parent):
    """Return a supported outline prediction; preserve the frozen arm's height command."""
    settings = model["refined"]
    mm = 1000 * (view["z"] - settings["reference_z_m"])
    if not np.isfinite(mm):
        raise ValueError("Non-finite camera height")
    x8 = np.r_[view["shape"], mm]
    extra = np.asarray(view["shape_extra_v1"])
    if extra.shape != (9,) or not np.isfinite(extra).all():
        raise ValueError("Expected nine finite station silhouette features")
    pred, margin, distance = _prediction(settings["outline"], np.r_[x8, extra])
    if _gate(settings["outline"], pred, margin, distance):
        return pred, parent[1], margin
    if parent[2] < settings["parent_margin"]:
        pred, margin, distance = _prediction(settings["depth"], x8)
        if _gate(settings["depth"], pred, margin, distance):
            return pred, parent[1], margin
    return parent


def _parent(model, observations):
    matrix = np.asarray([r["shape"] for r in model["training"]])
    classes = np.array([r["bin"] == "round" for r in model["training"]])
    d = np.linalg.norm((matrix[None, :, :] - observations[:, None, :7]) / model["scale"], axis=2)
    ix = np.argsort(d, axis=1)[:, :model["k"]]
    w = 1 / (.25 + np.take_along_axis(d, ix, axis=1))
    votes = (w * classes[ix]).sum(axis=1) / w.sum(axis=1)
    return votes >= .5, 2 * abs(votes - .5)


def _group_arrays(groups, extra):
    if len(groups) < 1:
        raise ValueError("Missing labeled order")
    arrays = []
    expected = None
    for rows in groups:
        names = [r["name"] for r in rows]
        family = {r["name"]: r["bin"] for r in rows}
        if len(names) != 44 or len(family) != 44 or (expected is not None and family != expected):
            raise ValueError("Expected different complete 44-SKU feeds")
        expected = family
        x = np.array([np.r_[r["shape"], r["shape_extra_v1"]] if extra else r["shape"] for r in rows])
        if (x.shape != (44, 17 if extra else 8) or not np.isfinite(x).all()
                or not all(x[:, 7] > 0) or not all(r["bin"] in ("round", "box") for r in rows)):
            raise ValueError("Invalid camera vector or label")
        arrays.append((x, np.array([r["bin"] == "round" for r in rows]), names))
    return arrays


def _make_bank(groups, weights, floors, n, min_margin):
    x = np.concatenate([g[0] for g in groups])
    y = np.concatenate([g[1] for g in groups])
    scale = np.maximum(x.std(axis=0), floors) / weights
    dist = np.linalg.norm((x[:, None] - x[None, :]) / scale, axis=2)
    # Each query compares only with separate physical orders to estimate support.
    start = 0
    for matrix, _, _ in groups:
        stop = start + len(matrix)
        dist[start:stop, start:stop] = np.inf
        start = stop
    if len(groups) == 1:
        # Only used in a two-order leave-one-out development check. Never fit
        # a production gate without multiple observed poses for every variant.
        np.fill_diagonal(dist, np.inf)
        cap = 1e6
    else:
        closest = dist.min(axis=1)
        cap = max(float(np.quantile(closest, .99) * 1.25), 1e-6)
    return dict(prototypes=x.tolist(), round_labels=y.tolist(), scale=scale.tolist(),
                neighbors=n, min_margin=min_margin, max_distance=cap)


def _batch(bank, x):
    matrix = np.asarray(bank["prototypes"])
    rounded = np.asarray(bank["round_labels"])
    d = np.linalg.norm((x[:, None] - matrix[None]) / bank["scale"], axis=2)
    n = bank["neighbors"]
    dr, db = [np.partition(d[:, mask], n-1, axis=1)[:, :n].mean(axis=1) for mask in (rounded, ~rounded)]
    margin = abs(dr-db) / np.maximum(dr+db, 1e-12)
    return dr < db, (margin >= bank["min_margin"]) & (d.min(axis=1) <= bank["max_distance"])


def _fallback(parent, depth, x):
    primary, conf = _parent(parent, x)
    pred, allowed = _batch(depth, x[:, :8])
    return np.where((conf < .65) & allowed, pred, primary)


def _order_stats(pred, groups):
    answers = []
    for i, (_, y, names) in enumerate(groups):
        actual = pred[44*i:44*(i+1)]
        answers.append(dict(correct=int(np.count_nonzero(actual == y)),
                            misses=[name for name, ok in zip(names, actual == y) if not ok]))
    return answers


def fit_refined(train_groups, calibration_groups, parent_vision, extra_train_groups, extra_calibration_groups):
    """Fit on complete physical orders and select using separate camera feeds."""
    if (len(train_groups) < 2 or len(extra_train_groups) < 2 or "refined" in parent_vision
            or len(parent_vision["scale"]) != 7):
        raise ValueError("Expected a seven-feature parent and multiple complete training feeds")
    old = _group_arrays(train_groups, False)
    old_val = _group_arrays(calibration_groups, False)
    new = _group_arrays(extra_train_groups, True)
    new_val = _group_arrays(extra_calibration_groups, True)
    # The depth branch only resolves uncertain seven-feature predictions. Fit
    # it solely on the historical training feeds, independent of outline fits.
    depth = _make_bank(old, np.r_[CONTOUR, 2.], FLOORS_8, 1, .25)
    val = np.concatenate([g[0] for g in new_val])
    fallback = _fallback(parent_vision, depth, val)
    folds = [(g, [o for j,o in enumerate(new) if i != j], _fallback(parent_vision, depth, g[0]))
             for i, g in enumerate(new)]
    best = None
    table = []
    for footprint, harmonic, n in product((1., 2.5), (1., 2.5), (1, 2)):
        weights = np.r_[.6 * CONTOUR, 1.5, [footprint]*3, [harmonic]*6]
        outline = _make_bank(new, weights, FLOORS_17, n, 0.)
        cv_banks = [_make_bank(t, weights, FLOORS_17, n, 0.) for _,t,_ in folds]
        for margin in (.075, .20, .35):
            outline["min_margin"] = margin
            pred, use = _batch(outline, val)
            v = _order_stats(np.where(use, pred, fallback), new_val)
            cv = []
            for (g, _, base), b in zip(folds, cv_banks):
                b["min_margin"] = margin
                f, u = _batch(b, g[0])
                cv.append(int(np.sum(np.where(u, f, base) == g[1])))
            counts = [s["correct"] for s in v]
            key = (sum(counts), min(counts), sum(cv), min(cv), -margin)
            settings = dict(footprint_weight=footprint, harmonic_weight=harmonic, neighbors=n,
                            min_margin=margin, calibration=v, leave_one_order_out=cv, accepted=int(use.sum()))
            table.append(settings)
            if best is None or key > best:
                best, choice, winner = key, settings, dict(outline)
    old_x = np.concatenate([g[0] for g in old_val])
    policy = dict(parent_vision, refined=dict(kind="rgbd_outline_gate_v1", reference_z_m=REFERENCE_Z_M,
                  parent_margin=.65, depth=depth, outline=winner))
    notes = dict(selected=choice, candidates=table, old_training_labels=44*len(old), new_training_labels=44*len(new),
                 old_calibration_parent=_order_stats(_parent(parent_vision, old_x)[0], old_val),
                 old_calibration_fallback=_order_stats(_fallback(parent_vision, depth, old_x), old_val),
                 fresh_calibration_parent=_order_stats(_parent(parent_vision, val)[0], new_val),
                 fresh_calibration_fallback=_order_stats(fallback, new_val))
    return policy, notes
