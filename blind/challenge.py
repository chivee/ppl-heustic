"""Frozen challenge generator and search. No simulator or policy imports."""
from dataclasses import dataclass, replace
import numpy as np

FAMILIES = ("burst", "colored", "spikes", "physics", "lag_bias")
TARGETS = ("raw", "threshold", "release")
METHODS = TARGETS + ("fixed", "carry", "cold", "predict")
RANDOM_N, LANES, REPEATS = 60, 6, 3
BUDGET = (4, 2, 2)
LIMIT = 1000


@dataclass(frozen=True)
class Case:
    panel: str
    family: str
    target: str
    lane: int
    trial: int
    seed: int
    point: tuple


def design(key):
    """Independent streams. Within one search lane probes share a world seed."""
    rng = np.random.default_rng([key, 1])
    seeds = iter(rng.choice(2_000_000_000, len(FAMILIES) * (
        RANDOM_N + len(TARGETS)*LANES*(REPEATS+1)), replace=False) + 100_000_000)
    random, discovery, repeats = [], [], []
    points = np.random.default_rng([key, 2])
    for family in FAMILIES:
        for lane in range(RANDOM_N):
            random.append(Case("random", family, "-", lane, 0, int(next(seeds)),
                               tuple(points.random(6))))
        for target in TARGETS:
            for lane in range(LANES):
                discovery.append(Case("search", family, target, lane, -1, int(next(seeds)), ()))
                repeats.append([int(next(seeds)) for _ in range(REPEATS)])
    return random, discovery, repeats


def perturb(case):
    """Generate a common exogenous tape before running any player."""
    a, b, c, d, e, f = case.point
    rng = np.random.default_rng([case.seed, 117])
    z = rng.normal(size=(LIMIT, 17))
    steps = np.arange(LIMIT)
    delay = np.zeros(LIMIT, dtype=bool)
    physics = {}
    # Half the profiles start clean. Vary intensity, duration, phase and cadence.
    onset = 0 if b < .5 else 15 + int(250*(b-.5))
    cycle = 50 + int(230*c)
    active = (steps >= onset) & ((steps-onset) % cycle < cycle*(.25+.60*d))
    high = .032 + .066*a
    scale = np.where(active, high, .004*e)
    if case.family == "burst":
        z[:, 8:] *= .25 + 2*f
    elif case.family == "colored":
        rho = -.85 + 1.8*f
        for t in range(1, LIMIT):
            z[t] = rho*z[t-1] + np.sqrt(1-rho*rho)*z[t]
    elif case.family == "spikes":
        # Sparse outliers on a lower, changing noise floor.
        hit = rng.random(LIMIT) < .015 + .16*f
        scale = np.where(active, high*np.where(hit, 2.8, .35), .004*e)
    elif case.family == "physics":
        physics = dict(friction_scale=.65+.7*e, mass_scale=.80+.4*f)
        scale = np.where(active, high, .008)
    elif case.family == "lag_bias":
        # Systematic measurement error and intermittent one-step action latency.
        delay = active & (rng.random(LIMIT) < .05+.75*f)
        z[:, :2] = .15*z[:, :2] + np.array([2*e-1, 1-2*c])
        z[:, 2:] *= .15
    else:
        raise ValueError(case.family)
    return z * scale[:, None], delay, physics


def solved(row):
    return row["steps"] >= 900 and row["score"] >= 4000


def rank(rows, target):
    other = [rows[k] for k in TARGETS if k != target]
    broken = rows[target]["steps"] < 500 and any(map(solved, other))
    regret = max(r["score"] for r in other) - rows[target]["score"]
    return broken, regret


def proposals(rng, bases, best, generation):
    for i, base in enumerate(bases):
        for j in range(BUDGET[generation]):
            if generation == 0:
                point = rng.random(6)
            else:
                center = best[i][0].point
                # Reflect into [0, 1] to avoid a pileup at the boundaries.
                move = rng.normal(0, .24/generation, 6)
                point = 1 - abs((center + move) % 2 - 1)
            yield i, replace(base, trial=sum(BUDGET[:generation])+j, point=tuple(point))


def search(key, bases, evaluate):
    """Only search scores enter the optimizer. Retain even unsuccessful lanes."""
    rng = np.random.default_rng([key, 3])
    best = [None]*len(bases)
    for generation in range(len(BUDGET)):
        jobs = list(proposals(rng, bases, best, generation))
        results = evaluate([case for _, case in jobs])
        for (i, case), rows in zip(jobs, results, strict=True):
            merit = rank(rows, case.target)
            if best[i] is None or merit > best[i][1]:
                best[i] = case, merit
    return [case for case, _ in best]


def holdout(winners, repeats):
    return [replace(case, panel="attack", trial=i, seed=seed)
            for case, seeds in zip(winners, repeats, strict=True)
            for i, seed in enumerate(seeds)]
