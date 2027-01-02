"""Compare pitch rules at the two most adverse old phase points per seed."""

import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from causes.contest import EXTRA, disturbance
from crosscheck import policy
from crosscheck.contest import run_candidate
from direct.score import insist
from outlook.score import verify

MODES = {1: "zero", 2: "height", 3: "reset_fallback", 4: "reset"}


def play(job):
    i, c, r, k = job

    class Variant(policy.Crosscheck):
        def _sense(self, o, t):
            x = super()._sense(o, t)
            if self.engine and k == 3 and abs(self.shift) < 0.015:
                self.tilt.bias = self.pitch_offset
            return x

    Variant.use_projection = False
    Variant.use_trim = k != 1
    Variant.track_bias = k != 4
    with patch.object(policy, "Crosscheck", Variant):
        a = run_candidate(c.seed, disturbance(c))
    return [
        i,
        k,
        a["score"],
        a["steps"],
        a["score"] - r["median5"]["score"],
        a["score"] - r["walker"]["score"],
        a["choice"],
    ]


def panel(log, paths):
    ids = {c: i for i, c in enumerate(log, 1)}
    for path in paths["median5"]:
        if path[0].family not in EXTRA:
            continue
        group = [c for c in path if log[c]["walker"]["trip"] >= 0]
        chosen = sorted(group, key=lambda c: log[c]["walker"]["score"] - log[c]["median5"]["score"])
        for c in chosen[:2]:
            yield ids[c], c, log[c]


def describe(items, values, k):
    scores = {key: [] for key in EXTRA}
    for (i, c, r), a in zip(items, values, strict=True):
        insist([i, k] == a[:2], "order")
        insist(
            a[2] - r["median5"]["score"] == a[4] and a[2] - r["walker"]["score"] == a[5], "delta"
        )
        scores[c.family].append(a[2:6])

    def stats(y):
        x = np.array(y)
        return {
            "n": len(y),
            "full": int(sum(x[:, 1] == 1000)),
            "mean": x[:, 0].mean(),
            "vs_median": x[:, 2].mean(),
            "vs_outlook": x[:, 3].mean(),
            "worst_vs_median": x[:, 2].min(),
        }

    return {key: stats(y) for key, y in scores.items()}


if __name__ == "__main__":
    points = list(panel(*verify()[:2]))
    with ProcessPoolExecutor(4) as pool:
        data = {
            name: describe(points, pool.map(play, [(*p, k) for p in points]), k)
            for k, name in MODES.items()
        }
    print(json.dumps(data, indent=2, allow_nan=False))
