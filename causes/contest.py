"""One attack family and one immutable seed per lane. Six independent rankings."""

from dataclasses import replace

import numpy as np

from blind.challenge import Case, solved
from direct.attack import BUDGET
from direct.attack import FAMILIES as PREVIOUS
from direct.attack import tape as previous_tape
from response.study import FAMILIES as DELAY

EXTRA = ("unload", "surface", "combined")
FAMILIES = PREVIOUS + EXTRA
CONTROLS = ("raw", "threshold", "median5")
METHODS = (*CONTROLS, "walker")
TARGETS = ("break", "stronger", *CONTROLS, "lowest")
LANES = 24
SIZE = LANES * len(FAMILIES)


def disturbance(case):
    if case.family in PREVIOUS:
        return (*previous_tape(case), None)
    if case.family not in EXTRA:
        raise ValueError(case.family)
    a, b, c, d, e, f = case.point
    rng = np.random.default_rng([case.seed, 821])
    onset = 120 + int(200 * a)
    noise = rng.normal(size=(1000, 17)) * (0.0005 + 0.006 * d)
    mass = 1.0 if case.family == "surface" else 0.92 - 0.10 * b
    friction = (
        1.0
        if case.family == "unload"
        else 1.0 + (0.12 + 0.20 * abs(2 * c - 1)) * (1 if c >= 0.5 else -1)
    )
    if case.family == "combined":
        # A temporary sensor fault may precede or follow the physical event.
        start = onset + int(150 * e) - 75
        noise[start : start + 160, :2] += [0.06 * (2 * f - 1), 0.085 * (1 - 2 * f)]
    return (
        noise,
        np.zeros(1000, dtype=bool),
        {},
        {"onset": onset, "mass_scale": mass, "friction_scale": friction},
    )


def rank(rows, target):
    score = rows["walker"]["score"]
    if target in CONTROLS:
        return rows[target]["score"] - score
    if target == "lowest":
        return -score
    gap = max(rows[m]["score"] for m in CONTROLS) - score
    if target == "stronger":
        return gap
    if target == "break":
        return rows["walker"]["steps"] < 500 and any(solved(rows[m]) for m in CONTROLS), gap
    raise ValueError(target)


def starts(key):
    seeds = np.random.default_rng([key, 653]).choice(500_000_000, SIZE, replace=False)
    return [
        Case("source", FAMILIES[i // LANES], "shared", i % LANES, -1, 7_500_000_000 + int(seed), ())
        for i, seed in enumerate(seeds)
    ]


def tournament(key, evaluate):
    base = starts(key)
    rng = np.random.default_rng([key, 654])
    paths = {name: [[] for _ in base] for name in TARGETS}
    best = {name: [None] * len(base) for name in TARGETS}
    log = {}
    for gen, count in enumerate(BUDGET):
        jobs = {}
        for i, root in enumerate(base):
            n = 3 if root.family in DELAY else 6
            for j in range(count):
                z = rng.normal(0.0, 0.24 / gen, n) if gen else rng.random(n)
                for target in TARGETS:
                    point = z
                    if gen:
                        parent = np.asarray(best[target][i].point)
                        point = 1 - abs((parent + z) % 2 - 1)
                    case = replace(root, trial=sum(BUDGET[:gen]) + j, point=tuple(point))
                    jobs.setdefault(case, []).append((target, i))
        for c, rows in zip(jobs, evaluate(list(jobs)), strict=True):
            log[c] = rows
            for name, i in jobs[c]:
                paths[name][i].append(c)
                prev = best[name][i]
                if prev is None or rank(rows, name) > rank(log[prev], name):
                    best[name][i] = c
    return log, paths, best
