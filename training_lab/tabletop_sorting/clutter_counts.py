"""Count schedules shared by incremental training and playback."""
import numpy as np

from clutter_stock import STOCK


def add_table_options(parser):
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument("--count", type=int, help="Fixed number of pieces per table")
    counts.add_argument("--count-range", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help=f"Random table sizes in an inclusive range from 1 to {len(STOCK)}")
    parser.add_argument("--item", choices=sorted(STOCK), help="Include this stock variant on every table")


def table_bounds(parser, args):
    if args.count_range is not None:
        low, high = args.count_range
    elif args.count is not None or args.item:
        low = high = args.count if args.count is not None else 1
    else:
        return None
    if not 1 <= low <= high <= len(STOCK):
        parser.error(f"Expected 1 <= MIN <= MAX <= {len(STOCK)}")
    return low, high


def stratified_counts(rng, bounds, number):
    """Draw from bands across the range; exhaust a small range before repeating it."""
    low, high = bounds
    values = np.arange(low, high + 1)
    if len(values) < number:
        full, remainder = divmod(number, len(values))
        selected = list(values) * full + rng.permutation(values)[:remainder].tolist()
    else:
        selected = [rng.choice(band) for band in np.array_split(values, number)]
    return [int(n) for n in rng.permutation(selected)]


def evaluation_counts(rng, bounds):
    low, high = bounds
    if low == high:
        return [low]
    if high == low + 1:
        return [low, high]
    return [low, int(rng.integers(low + 1, high)), high]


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
