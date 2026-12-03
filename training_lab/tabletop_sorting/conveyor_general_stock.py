"""Full-catalog feeds and previously unseen parts for a conveyor transfer test."""
import numpy as np


# Nominal width, depth and height in mm. Hold these parts out of calibration.
_TRANSFER_PROFILES = {
    "smooth_cam": ("round", 38, 29, 25),
    "rounded_triangle": ("round", 34, 33, 22),
    "slant_block": ("box", 39, 27, 24),
    "clipped_plate": ("box", 37, 32, 23),
}
EXTRA_STOCK = {
    f"{family}_{size}": (kind, *(round(value * scale, 2) for value in (width, depth, height)))
    for family, (kind, width, depth, height) in _TRANSFER_PROFILES.items()
    for size, scale in (("small", .88), ("large", 1.08))
}


def profile_outline(family, w, d):
    """Return normalized CCW vertices for extrusion by the existing mesh builder."""
    if family not in _TRANSFER_PROFILES:
        return None
    if family == "slant_block":
        return [(-1., -1.), (.50, -1.), (1., 1.), (-.50, 1.)]
    if family == "clipped_plate":
        # Clip two opposite corners of a rectangular plate with 45-degree cuts.
        cut = .33 * min(w, d)
        dx, dy = 2 * cut / w, 2 * cut / d
        return [(-1. + dx, -1.), (1., -1.), (1., 1. - dy),
                (1. - dx, 1.), (-1., 1.), (-1., -1. + dy)]

    # A smooth convex support curve x(theta) = h*n + h'*t.
    # For both profiles h + h'' stays positive over the entire revolution.
    angle = np.arange(64) * (2 * np.pi / 64)
    if family == "rounded_triangle":
        h = 1. + .090 * np.cos(3 * angle)
        derivative = -.270 * np.sin(3 * angle)
    else:  # Smooth asymmetric cam with different curvatures at its two ends.
        h = 1. + .065 * np.cos(2 * angle) + .047 * np.sin(3 * angle) + .010 * np.sin(4 * angle)
        derivative = -.130 * np.sin(2 * angle) + .141 * np.cos(3 * angle) + .040 * np.cos(4 * angle)
    x = h * np.cos(angle) - derivative * np.sin(angle)
    y = h * np.sin(angle) + derivative * np.cos(angle)
    vertices = np.column_stack((x, y))
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    return (2 * (vertices - lo) / (hi - lo) - 1).tolist()


def _balanced_recipes(stock, seed, count):
    """Visit each size of each part once per block, with new poses and masses."""
    if count is not None and count < 1:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(seed)
    pools = [sorted(name for name, data in stock.items() if data[0] == kind)
             for kind in ("round", "box")]
    sequence = 0
    while count is None or sequence < count:
        for pair in zip(rng.permutation(pools[0]), rng.permutation(pools[1]), strict=True):
            for name in rng.permutation(pair):
                sequence += 1
                yield sequence, (str(name), float(rng.uniform(-np.pi, np.pi)),
                                 float(rng.uniform(-.016, .016)), int(rng.integers(6)),
                                 float(rng.uniform(.013, .032)))
                if sequence == count:
                    return


def catalog_recipes(seed, count=36):
    """A complete block covers the original 18 profiles in both sizes."""
    from clutter_stock import STOCK
    yield from _balanced_recipes(STOCK, seed, count)


def transfer_recipes(seed, count=8):
    """A complete block covers only the four unseen profiles in both sizes."""
    yield from _balanced_recipes(EXTRA_STOCK, seed, count)
