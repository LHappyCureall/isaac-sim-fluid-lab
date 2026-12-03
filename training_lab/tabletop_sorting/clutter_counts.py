"""Count schedules shared by incremental training and playback."""
import numpy as np

from clutter_stock import STOCK

# The reachable area and the bins are reused between batches of a larger order.
TRAY_CAPACITY = 40


def feed_trays(count, seed):
    """Yield (batch size, layout seed). Only the current batch needs rigid bodies."""
    if count < 1 or seed < 0:
        raise ValueError("Expected positive count and non-negative seed")
    for i in range((count + TRAY_CAPACITY - 1) // TRAY_CAPACITY):
        total = seed + i
        batch_seed = seed if i == 0 else (1 << 128) + total * (total + 1) // 2 + i
        yield min(TRAY_CAPACITY, count - i * TRAY_CAPACITY), batch_seed


def draw_count(rng, low, high):
    if high < np.iinfo(np.int64).max:
        return int(rng.integers(low, high + 1))
    width = high - low + 1
    bits = (width - 1).bit_length()
    while True:
        offset = int.from_bytes(rng.bytes((bits + 7) // 8), "little") & ((1 << bits) - 1)
        if offset < width:
            return low + offset


def add_table_options(parser):
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument("--count", type=int, help="Pieces per order; up to 40 arrive together")
    counts.add_argument("--count-range", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Inclusive range of positive order sizes; larger orders use successive batches")
    parser.add_argument("--item", choices=sorted(STOCK), help="Include this stock variant on every table")


def table_bounds(parser, args):
    if args.count_range is not None:
        low, high = args.count_range
    elif args.count is not None or args.item:
        low = high = args.count if args.count is not None else 1
    else:
        return None
    if not 1 <= low <= high:
        parser.error("Expected 1 <= MIN <= MAX")
    return low, high


def stratified_counts(rng, bounds, number):
    """Draw from bands across the range; exhaust a small range before repeating it."""
    low, high = bounds
    width = high - low + 1
    if width < number:
        full, remainder = divmod(number, width)
        selected = list(range(low, high + 1)) * full
        selected.extend(low + int(i) for i in rng.permutation(width)[:remainder])
    else:
        size, extra = divmod(width, number)
        selected = []
        for band in range(number):
            end = low + size + int(band < extra)
            selected.append(draw_count(rng, low, end - 1))
            low = end
    return [selected[i] for i in rng.permutation(number)]


def evaluation_counts(rng, bounds):
    low, high = bounds
    if low == high:
        return [low]
    if high == low + 1:
        return [low, high]
    return [low, draw_count(rng, low + 1, high - 1), high]


def counts_for_round(bounds, seed):
    if bounds is None:
        return ([16]*4+[36,16,36,16,36,36], [16,36,16,36], [16,36], [16,36,16,36])
    rng = np.random.default_rng(seed)
    return (stratified_counts(rng, bounds, 10), stratified_counts(rng, bounds, 4),
            evaluation_counts(rng, bounds), evaluation_counts(rng, bounds) + evaluation_counts(rng, bounds))


def deployment_path(root, default, bounds, item):
    if bounds is None:
        return default
    low, high = bounds
    scope = f"counts_{low}_{high}"
    if item:
        scope += "_" + item
    return root / "clutter_models" / (scope + ".json")
