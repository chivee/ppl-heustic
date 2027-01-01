"""Matched initial proposals, a separate adaptive path for every attack objective."""
from dataclasses import replace

import numpy as np

from blind.challenge import Case, solved
from direct.attack import FAMILIES, CONTROLS, BUDGET, tape
from robust.challenge import FAMILIES as MIXED

LANES = 48
TARGETS = ("break", "stronger", "raw", "threshold", "lowest")
METHODS = (*CONTROLS, "adaptive")
SIZE = len(FAMILIES)*LANES


def rank(rows, target):
    score = rows["adaptive"]["score"]
    if target == "lowest":
        return -score
    if target in CONTROLS:
        return rows[target]["score"]-score
    gap = max(rows[m]["score"] for m in CONTROLS)-score
    if target == "stronger":
        return gap
    if target == "break":
        witness = rows["adaptive"]["steps"] < 500 and any(solved(rows[m]) for m in CONTROLS)
        return witness, gap
    raise ValueError(target)


def bases(key):
    seeds = np.random.default_rng([key, 11]).choice(500_000_000, SIZE, replace=False)
    return [Case("multi", f, "shared", lane, -1,
                 5_500_000_000+int(seeds[i*LANES+lane]), ())
            for i, f in enumerate(FAMILIES) for lane in range(LANES)]


def contest(key, evaluate):
    """Cache only identical (seed, family, trial, parameters) conditions.

    Each objective sees four shared proposals and four mutations of its own
    winners. A shared standardized displacement never imports other scores.
    """
    starts = bases(key)
    rng = np.random.default_rng([key, 12])
    paths = {target: [[] for _ in starts] for target in TARGETS}
    best = {target: [None]*SIZE for target in TARGETS}
    records = {}
    for gen, count in enumerate(BUDGET):
        jobs = {}
        for i, c in enumerate(starts):
            dim = 6 if c.family in MIXED else 3
            for j in range(count):
                draw = rng.normal(0., .24/gen, dim) if gen else rng.random(dim)
                for target in TARGETS:
                    if gen:
                        parent = np.asarray(best[target][i].point)
                        point = 1.-abs((parent+draw) % 2.-1.)
                    else:
                        point = draw
                    case = replace(c, trial=sum(BUDGET[:gen])+j, point=tuple(point))
                    jobs.setdefault(case, []).append((target, i))
        for c, row in zip(jobs, evaluate(list(jobs)), strict=True):
            records[c] = row
            for target, i in jobs[c]:
                paths[target][i].append(c)
                prev = best[target][i]
                if prev is None or rank(row, target) > rank(records[prev], target):
                    best[target][i] = c
    return records, paths, best


def switches(key):
    """Secondary, matched sudden changes of all body masses and inertias."""
    rng = np.random.default_rng([key, 13])
    seeds = rng.choice(500_000_000, 96, replace=False)
    return [dict(seed=6_000_000_000+int(s), onset=int(rng.integers(140, 301)),
                 mass=float(1. + (-1 if i % 2 == 0 else 1)*rng.uniform(.08, .18)),
                 sigma=.003 if i % 4 >= 2 else 0.)
            for i, s in enumerate(seeds)]
