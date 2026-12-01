"""Fresh random dry-cup orders and named tray destinations. Units are metres."""
import numpy as np

IDS = "ABCDE"
SLOTS = {name: (.275 + .095*i, .155) for i, name in enumerate(IDS)}
COLORS = ((.95,.012,.012), (.012,.85,.025), (.012,.035,.98), (.9,.01,.9), (.95,.85,.01))
# Inactive bodies rest on a separate support well outside the camera and robot reach.
STORAGE = {name: (1.10 + .11*i, .60) for i, name in enumerate(IDS)}


def fixture(seed, count):
    if not 1 <= count <= len(IDS):
        raise ValueError("Count must be 1 to 5")
    rng = np.random.default_rng(seed)
    sequence = "".join(rng.permutation(list(IDS))[:count])
    layout = str(rng.choice(["scattered", "near_edge", "neighbors"]))
    xy, yaw, mass, offsets = dict(STORAGE), dict.fromkeys(IDS, 0.), dict.fromkeys(IDS, .054), {}
    points = []
    low, high = np.array([.300, -.237]), np.array([.620, -.064])
    for i, name in enumerate(sequence):
        for j in range(1500):
            point = rng.uniform(low, high)
            if layout == "near_edge" and i == 0:
                axis = int(rng.integers(2))
                point[axis] = rng.choice([low[axis], high[axis]]) + rng.uniform(-.001,.001)
            if layout == "neighbors" and i == 1 and j < 180:
                theta = rng.uniform(-np.pi, np.pi)
                point = points[0] + rng.uniform(.094, .112)*np.array([np.cos(theta), np.sin(theta)])
                if (point < low).any() or (point > high).any():
                    continue
            if all(np.linalg.norm(point-other) >= .093 for other in points):
                break
        else:
            raise RuntimeError(f"No separated layout for seed {seed}")
        points.append(point)
        xy[name] = point.tolist()
        yaw[name] = float(rng.uniform(-75.,75.))
        mass[name] = float(rng.uniform(.045,.065))
        error_mm = rng.uniform(0.,34.)
        angle = rng.uniform(0.,2*np.pi)
        offsets[name] = (error_mm * .001 * np.array([np.cos(angle),np.sin(angle)])).tolist()
    return dict(seed=seed, count=count, layout=layout, sequence=sequence, xy=xy,
                yaw=yaw, mass=mass, offsets=offsets)
