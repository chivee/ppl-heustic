"""Search exclusively against the new actor. Selection is final, with NO new seed."""
import numpy as np

from blind.challenge import Case, solved
from robust import challenge as mixed
from response import study as delay

FAMILIES = mixed.FAMILIES + delay.FAMILIES
LANES = 24
BUDGET = (4, 2, 2)
CONTROLS = ("raw", "threshold")
METHODS = CONTROLS + ("direct",)


def tape(c):
    if c.family in mixed.FAMILIES:
        return mixed.perturb(c)
    if c.family in delay.FAMILIES:
        return np.zeros((1000, 17)), delay.tape(c), {}
    raise ValueError(c.family)


def merit(scores):
    # Identical to robust.challenge.merit with the new method as sole target.
    direct = scores["direct"]
    broken = direct["steps"] < 500 and any(solved(scores[k]) for k in CONTROLS)
    regret = max(scores[k]["score"] for k in CONTROLS) - direct["score"]
    return broken, regret


def tournament(key, evaluate):
    size = LANES*len(FAMILIES)
    seeds = np.random.default_rng([key, 71]).choice(500_000_000, size, replace=False)
    rng = np.random.default_rng([key, 72])
    best = [None]*size
    for gen, count in enumerate(BUDGET):
        cases = []
        for i in range(size):
            family = FAMILIES[i//LANES]
            dim = 6 if family in mixed.FAMILIES else 3
            for j in range(count):
                if gen == 0:
                    p = rng.random(dim)
                else:
                    p = best[i][0].point + rng.normal(0, .24/gen, dim)
                    p = 1-abs(p % 2-1)
                cases.append(Case("direct", family, "direct", i % LANES, sum(BUDGET[:gen])+j,
                                  int(seeds[i])+5_000_000_000, tuple(p)))
        for j, (c, rows) in enumerate(zip(cases, evaluate(cases), strict=True)):
            i = j//count
            value = merit(rows)
            if best[i] is None or value > best[i][1]:
                best[i] = c, value
    # Return the original case objects, not new draws of the same parameters.
    return [case for case, _ in best]
