"""Local point history and a six-action contextual bandit for air hockey."""
from collections import defaultdict, deque
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

ACTIONS = {f"{lane}_{pace}": (target, duration)
           for lane, target in (("straight", None), ("left", -.074), ("right", .074))
           for pace, duration in (("normal", .29), ("fast", .22))}
BASE = "straight_normal"
CONTEXTS = ("serve", "left", "center", "right")


def context(server, first_swing, y):
    if server == "Franka" and first_swing:
        return "serve"
    return "left" if y < -.045 else "right" if y > .045 else "center"


def read_profile(path):
    data = json.loads(Path(path).read_text("utf8"))
    profile = data["defaults"]
    if data["schema"] != "hockey_point_tactics_v1" or set(profile) != set(CONTEXTS) or any(v not in ACTIONS for v in profile.values()):
        raise ValueError("Invalid hockey tactics profile")
    return profile


class PointLearner:
    """One strategy for the whole point. Only a scored human point supplies a win/loss."""
    def __init__(self, defaults):
        self.defaults = defaults.copy()
        self.counts = defaultdict(lambda: [0, 0])
        self.recent_losses = deque(maxlen=2)

    def observe(self, row):
        key = row.get("context"), row.get("action")
        if (row.get("schema") != 1 or row.get("opponent") != "human" or key[0] not in self.defaults
                or key[1] not in ACTIONS or row.get("outcome") not in ("win","loss")):
            return
        entry = self.counts[key]
        entry[0] += int(row["outcome"] == "win")
        entry[1] += 1
        if row["outcome"] == "loss":
            self.recent_losses.append(key[1])
        else:
            self.recent_losses.clear()

    def select(self, ctx):
        action, reason = self._usual_choice(ctx)
        if tuple(self.recent_losses) == (action, action):
            # Try another lane at the same stroke speed. Count trials in this
            # context only, even when both losses came from different openings.
            pace = ACTIONS[action][1]
            alternatives = [a for a in ACTIONS if a != action and ACTIONS[a][1] == pace]
            probe = min(alternatives, key=lambda a: (self.counts[ctx, a][1], a))
            return probe, "explore_after_losses"
        return action, reason

    def _usual_choice(self, ctx):
        default = self.defaults[ctx]
        total = sum(self.counts[ctx, a][1] for a in ACTIONS)
        if total % 4 == 3:
            return min(ACTIONS, key=lambda a: (self.counts[ctx, a][1], a != default, a)), "explore"
        # Four equivalent prior points favour the tested default. Require
        # three human observations before exploiting a different action.
        def estimate(a):
            wins, n = self.counts[ctx, a]
            return (wins + (2.5 if a == default else 2)) / (n + 4)
        eligible = [a for a in ACTIONS if a == default or self.counts[ctx, a][1] >= 3]
        return max(eligible, key=lambda a: (estimate(a), a == default)), "exploit"


def completed_points(root):
    for file in sorted(Path(root).glob("*/points.jsonl")):
        with file.open(encoding="utf8") as source:
            for line in source:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # An interruption can leave an incomplete last append.
                    continue
                if isinstance(row, dict) and row.get("schema")==1 and row.get("opponent")=="human":
                    yield row


class HumanJournal:
    def __init__(self, root, learner):
        root = Path(root)
        for row in completed_points(root):
            learner.observe(row)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = root / (stamp + "-" + uuid4().hex[:10])
        self.path.mkdir(parents=True, exist_ok=False)
        self.events = (self.path/"events.jsonl").open("x", encoding="utf8", buffering=1)
        self.points = (self.path/"points.jsonl").open("x", encoding="utf8", buffering=1)

    def event(self, point, tick, name, **fields):
        self.events.write(json.dumps(dict(point=point,tick=tick,event=name,**fields),allow_nan=False)+"\n")

    def finish(self, row):
        self.points.write(json.dumps(row,allow_nan=False)+"\n")

    def close(self):
        self.events.close()
        self.points.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Show local scored human points by situation and tactic.")
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    groups = defaultdict(lambda: [0, 0])
    for row in completed_points(root):
        if row.get("action") in ACTIONS and row.get("outcome") in ("win", "loss"):
            counts = groups[row["context"],row["action"]]
            counts[0] += int(row["outcome"]=="win")
            counts[1] += 1
    print("context / tactic: Franka wins / scored points")
    for (ctx, action), (wins, n) in sorted(groups.items()):
        print(f"{ctx} / {action}: {wins} / {n}")
