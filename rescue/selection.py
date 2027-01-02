"""Descriptive sensitivity to search effort on the same paths."""

import itertools
import json

import numpy as np

from causes.contest import CONTROLS, FAMILIES
from causes.explain import decomposition
from causes.score import objective
from direct.score import insist
from rescue.score import verify


def stage(log, paths, m, budget):
    selected = [max(path[:budget], key=lambda c: objective(log[c], m)) for path in paths]
    split = decomposition(log, selected, m)
    gap = np.array([log[c]["walker"]["score"] - log[c][m]["score"] for c in selected])
    return split | {
        "wins": int((gap > 0).sum()),
        "ties": int((gap == 0).sum()),
        "losses": int((gap < 0).sum()),
        "changed_at_last_step": sum(c.trial == budget - 1 for c in selected),
        "family": {
            f: np.mean([d for d, c in zip(gap, selected, strict=True) if c.family == f])
            for f in FAMILIES
        },
    }


def sensitivity(log, paths, best):
    results = {}
    for m in CONTROLS:
        seq = [stage(log, paths[m], m, n) for n in range(1, 9)]
        insist(
            all(s["delta"] >= t["delta"] for s, t in itertools.pairwise(seq)),
            "wrong direction",
        )
        insist(
            seq[-1]["delta"] == decomposition(log, best[m], m)["delta"],
            "different terminal estimate",
        )
        results[m] = seq
    return results


if __name__ == "__main__":
    print(json.dumps(sensitivity(*verify()[:3]), indent=2, allow_nan=False))
