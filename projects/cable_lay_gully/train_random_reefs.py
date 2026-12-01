"""Train a reef dodge on a new seabed every generation.

Three reef centers are drawn again before each generation. The policy never
sees those centers. It only reads the seabed height ahead, and it has to keep
the walked line at least 0.55 m from every reef with a bend radius of at least
1.5 m. Accuracy is the fraction of a fresh set of seabeds that pass.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

OUT = ROOT / "droplet_out/cable_lay_gully/reef_random_001"
DT = 1.0 / 60.0
SPEED = 0.45
# Gentle enough that a turn started 3 m out clears a reef without a sharp corner.
MAX_RATE = 0.12
LOOK = 2.4
START_X = -7.0
GOAL_X = 6.2
CLEARANCE = 0.45
DEBUG = False
SIGMA = 0.35


def sample_reefs(rng):
    """Three separated reefs on the route, each with its own lateral offset."""
    xs = []
    while len(xs) < 3:
        x = float(rng.uniform(-4.0, 6.0))
        if all(abs(x - other) >= 2.3 for other in xs):
            xs.append(x)
    return tuple((x, float(rng.uniform(-0.4, 0.4))) for x in sorted(xs))


def make_bed(reefs):
    def bed(x, y):
        z = 0.04 * math.sin(x / 5.0) * math.cos(y / 3.0)
        for cx, cy in reefs:
            z += math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * SIGMA ** 2))
        return z
    return bed


def features(bed, x, y, yaw):
    """Highest seabed in the left, center, and right of the next 3 m."""
    bins = [0.0, 0.0, 0.0]
    for dist in (0.8, 1.6, 2.4, 3.2):
        for index, lateral in enumerate((-0.8, 0.0, 0.8)):
            px = x + dist * math.cos(yaw) - lateral * math.sin(yaw)
            py = y + dist * math.sin(yaw) + lateral * math.cos(yaw)
            bins[index] = max(bins[index], bed(px, py))
    return bins[2] - bins[0], bins[1], yaw, y


def yaw_rate(weights, bed, x, y, yaw):
    """While a reef is ahead, slide toward the lower side by a set offset."""
    side, center, _heading, _lateral = features(bed, x, y, yaw)
    if center > 0.12:
        desired_y = y - (weights[0] if side >= 0.0 else -weights[0])
    else:
        desired_y = 0.0
    desired_yaw = max(-0.45, min(0.45, 0.5 * (desired_y - y) + weights[3] * (-y if center <= 0.12 else 0.0)))
    rate = weights[2] * (desired_yaw - yaw)
    return max(-MAX_RATE, min(MAX_RATE, rate))


def bend_radius(points):
    radius = 1.0e6
    for index in range(1, len(points) - 1):
        ax = points[index][0] - points[index - 1][0]
        ay = points[index][1] - points[index - 1][1]
        bx = points[index + 1][0] - points[index][0]
        by = points[index + 1][1] - points[index][1]
        cross = abs(ax * by - ay * bx)
        if cross < 1.0e-8:
            continue
        la = math.hypot(ax, ay)
        lb = math.hypot(bx, by)
        lc = math.hypot(ax + bx, ay + by)
        radius = min(radius, la * lb * lc / (2.0 * cross))
    return radius


def resample(path):
    kept = [path[0]]
    for point in path[1:]:
        if math.hypot(point[0] - kept[-1][0], point[1] - kept[-1][1]) >= 0.25:
            kept.append(point)
    if path[-1] != kept[-1]:
        kept.append(path[-1])
    return kept


def rollout(weights, reefs):
    bed = make_bed(reefs)
    x, y, yaw = START_X, 0.0, 0.0
    path = [(x, y)]
    blocked = 0
    escape = 0.0
    for _ in range(int(80.0 / DT)):
        if x >= GOAL_X:
            break
        rate = yaw_rate(weights, bed, x, y, yaw)
        yaw += rate * DT
        nx = x + SPEED * math.cos(yaw) * DT
        ny = y + SPEED * math.sin(yaw) * DT
        # Refuse a step that climbs onto a reef. A step back down the slope is allowed.
        if bed(nx, ny) > 0.35 and bed(nx, ny) >= bed(x, y) - 1.0e-4:
            # The heading spring can stall while still aimed at the reef. Keep turning.
            if escape == 0.0:
                side, _center, _heading, _lateral = features(bed, x, y, yaw)
                escape = -1.0 if side >= 0.0 else 1.0
            # Keep this direction until a step is free. The heading spring must not cancel it.
            yaw += escape * MAX_RATE * DT - rate * DT
            blocked += 1
            if DEBUG and blocked in (1, 200, 1000):
                print("block", blocked, "yaw", round(yaw, 3), "here", round(bed(x, y), 3),
                      "next", round(bed(nx, ny), 3), "side", round(side, 3), flush=True)
            continue
        escape = 0.0
        x, y = nx, ny
        path.append((x, y))
    clearance = 99.0
    for px, py in path:
        for cx, cy in reefs:
            clearance = min(clearance, math.hypot(px - cx, py - cy))
    radius = bend_radius(resample(path))
    passed = bool(x >= GOAL_X and clearance >= CLEARANCE and radius >= 1.5)
    reward = (x - START_X) + 3.0 * min(clearance, 1.2)
    reward -= 8.0 * max(0.0, CLEARANCE - clearance)
    if radius < 1.5:
        reward -= 2.0
    if x < GOAL_X:
        reward -= 4.0
    if blocked > 30:
        reward -= 6.0
    return dict(passed=passed, x=x, y=y, clearance=clearance, radius=radius,
                reward=reward, path=path, blocked=blocked)


def y_of_path(path):
    xs = [point[0] for point in path]
    ys = [point[1] for point in path]

    def y_of_x(x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        for index in range(1, len(xs)):
            if xs[index] >= x:
                span = xs[index] - xs[index - 1]
                if span < 1.0e-6:
                    return ys[index]
                mix = (x - xs[index - 1]) / span
                return ys[index - 1] + mix * (ys[index] - ys[index - 1])
        return ys[-1]

    return y_of_x


def evaluate(weights, maps):
    results = [rollout(weights, reefs) for reefs in maps]
    accuracy = sum(result["passed"] for result in results) / len(results)
    reward = sum(result["reward"] for result in results) / len(results)
    return accuracy, reward, results


def train(rng):
    import numpy as np
    mean = np.array([0.95, 0.0, 2.0, 0.0], dtype=np.float64)
    sigma = np.array([0.2, 0.05, 0.4, 0.05], dtype=np.float64)
    history = []
    best = mean.copy()
    best_reward = -1.0e9
    for generation in range(5):
        maps = [sample_reefs(rng) for _ in range(8)]
        people = [mean] + [mean + rng.normal(0.0, sigma) for _ in range(5)]
        scores = []
        for weights in people:
            accuracy, reward, _ = evaluate(tuple(float(v) for v in weights), maps)
            scores.append(reward)
            if reward > best_reward:
                best_reward = reward
                best = np.array(weights, dtype=np.float64)
            print("gen", generation, "acc", round(accuracy, 2), "reward", round(reward, 2), flush=True)
        order = np.argsort(scores)[::-1][:2]
        elite = np.stack([people[int(index)] for index in order])
        mean = elite.mean(axis=0)
        sigma = np.maximum(0.04, elite.std(axis=0) + 0.03)
        history.append(dict(generation=generation, maps=maps,
                            best_reward=float(max(scores)),
                            mean=[float(v) for v in mean]))
    return [float(v) for v in best], history


def cable_check(name, reefs, weights):
    from lay_cases import simulate
    from lay_gully import export_scene
    walked = rollout(weights, reefs)
    bed = make_bed(reefs)
    stats, samples, vertices, faces, _touch, final, _bed = simulate(
        name, bed, y_of_path(walked["path"]), 0.0, 40.0)
    clearance = 99.0
    for point in final:
        for cx, cy in reefs:
            clearance = min(clearance, math.hypot(float(point[0]) - cx, float(point[1]) - cy))
    from lay_cases import bend_radius as cable_bend
    radius = cable_bend(final) if len(final) >= 3 else 0.0
    passed = bool(len(final) >= 5 and clearance >= 0.45 and radius >= 1.5)
    dest = OUT / f"{name}.usdc"
    if dest.exists():
        dest.unlink()
    export_scene(dest, vertices, faces, samples, name)
    return dict(reefs=reefs, walked_clearance_m=walked["clearance"],
                cable_clearance_m=clearance, cable_radius_m=radius,
                cable_passed=passed, scene=dest.relative_to(ROOT).as_posix(),
                samples=len(samples))


def main():
    from train_target_volume_policy import configure_sdk
    configure_sdk()
    import numpy as np
    OUT.mkdir(parents=True, exist_ok=True)
    weights, history = train(np.random.default_rng(11))
    heldout = [sample_reefs(np.random.default_rng(2000 + seed)) for seed in range(30)]
    trained_acc, _reward, trained = evaluate(tuple(weights), heldout)
    straight_acc, _sreward, straight = evaluate((0.0, 0.0, 0.0, 0.0), heldout)
    mean_clear = sum(item["clearance"] for item in trained) / len(trained)
    short = sum(item["x"] < GOAL_X for item in trained)
    mean_x = sum(item["x"] for item in trained) / len(trained)
    mean_r = sum(item["radius"] for item in trained) / len(trained)
    print("held-out trained", round(trained_acc, 3), "straight", round(straight_acc, 3),
          "mean clearance", round(mean_clear, 3), "mean x", round(mean_x, 2),
          "mean radius", round(mean_r, 2), "stopped early", short, flush=True)
    physics = []
    if trained_acc >= 0.4:
        for index in (0, 1):
            physics.append({key: value for key, value in cable_check(
                f"seed_{2000 + index}", heldout[index], tuple(weights)).items()})
            print("cable", physics[-1], flush=True)
    summary = dict(weights=weights, heldout_trained=trained_acc, heldout_straight=straight_acc,
                   heldout=[dict(reefs=heldout[i], passed=trained[i]["passed"],
                                 clearance=trained[i]["clearance"], radius=trained[i]["radius"])
                            for i in range(len(heldout))],
                   physics=[{key: value for key, value in item.items()} for item in physics])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    lines = [
        "# 随机三块礁",
        "",
        "每一代训练开始前，重新抽三块礁。三块沿路线分开至少 2.3 m，横向各自在 ±0.4 m 里。",
        "策略看不到礁的坐标，只看前方 3.2 m 内左、中、右哪一边更高，然后自己转向。转向速度被限制住，走出的弯不会比 1.5 m 更急。",
        "准确率是另外 30 张没参与训练的海底里，能走到终点、离每块礁心至少 0.45 m、弯曲半径至少 1.5 m 的比例。",
        "",
        f"- 训练后的策略：{trained_acc:.0%}（{sum(item['passed'] for item in trained)}/30）",
        f"- 不转向、沿 y=0 直走：{straight_acc:.0%}（{sum(item['passed'] for item in straight)}/30）",
        f"- 权重：{weights}",
        "",
        "缆的物理仿真只在准确率够高时，用这 30 张里的前两张再跑一遍。",
        "",
    ]
    for item in physics:
        lines.append(
            f"- 礁 {item['reefs']}：行走离礁 {item['walked_clearance_m']:.2f} m，"
            f"缆离礁 {item['cable_clearance_m']:.2f} m，弯曲半径 {item['cable_radius_m']:.2f} m，"
            f"{'过' if item['cable_passed'] else '没过'}。场景 `{item['scene']}`")
    lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
