"""Speed and projection alternatives evaluated on two old development panels."""

import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from balance.policy import Balance
from balance.score import verify
from causes.contest import EXTRA, disturbance
from outlook.contest import run_candidate
from stride.tracker import GAINS

RANDOM = [
    (0.65, 0.25),
    (0.9, 0),
    (0.45, 0.45),
    (0.7, -0.2),
    (0.85, 0.42),
    (0.45, 0),
    (0.1, 0.55),
    (0.7, 0.25, 405),
]
HARD = [(0.9, 0), (1.30, 0), (0.95, 0.2), (1.55, -0.1)]


class Tune:
    def __init__(self, plant, speed, lead, at=0):
        self.plant = plant
        self.speed = speed
        self.lead = lead
        self.at = at

    def __call__(self, o, t):
        y = o.copy()
        if t >= self.at:
            y[:, 8] -= self.speed
            y[:, :8] -= self.lead * 0.008 * y[:, 9:] / GAINS
        return self.plant(y, t)


def play(task):
    from outlook import policy

    line, c, r, h = task

    class Probe(Balance):
        def select(self):
            super().select()
            if self.engine is not None:
                self.engine.plant = Tune(self.engine.plant, *h)

        def adjust(self):
            pass

        opportunity = evidence = None

    with patch.object(policy, "Outlook", Probe):
        a = run_candidate(c.seed, disturbance(c))
    return [
        line,
        a["score"],
        a["steps"],
        *[a["score"] - r[m]["score"] for m in ("median5", "walker", "raw")],
    ]


def panels():
    log, paths, _, _ = verify()
    ids = {c: i for i, c in enumerate(log)}
    initial = [
        (ids[c], c, r)
        for c, r in log.items()
        if c.family in EXTRA and c.trial == 0 and r["walker"]["trip"] >= 0
    ]
    hard = []
    for path in paths["median5"]:
        if path[0].family not in EXTRA:
            continue
        close = sorted(path, key=lambda c: log[c]["walker"]["score"] - log[c]["median5"]["score"])
        for c in close[:2]:
            hard.append((ids[c], c, log[c]))
    return [("first", initial, RANDOM), ("difficult", hard, HARD)]


def describe(h, y):
    return {
        "speed": h[0],
        "shorten": h[1],
        "start": h[2] if len(h) > 2 else 210,
        "n": len(y),
        "score": y[:, 1].mean(),
        "full": int(sum(y[:, 2] == 1000)),
        "median5": y[:, 3].mean(),
        "balance": y[:, 4].mean(),
        "raw": y[:, 5].mean(),
        "worst": y[:, 3].min(),
    }


if __name__ == "__main__":
    answer = {}
    with ProcessPoolExecutor(4) as pool:
        for name, items, modes in panels():
            answer[name] = []
            for h in modes:
                y = np.array(list(pool.map(play, [(*a, h) for a in items])))
                answer[name].append(describe(h, y))
    print(json.dumps(answer, indent=2, allow_nan=False))
