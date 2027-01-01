"""New, single-target tournament. No controller or simulator access here."""
from dataclasses import replace
import numpy as np
from blind.challenge import Case, perturb as old_perturb, solved

FAMILIES = ("offset", "latency", "drift_lag", "lag_bias", "glitches", "traction")
LANES, REPEATS = 16, 3
BUDGET = (4, 2, 2)
BASELINES = ("raw", "threshold")
SEARCH = BASELINES + ("full",)
TEST = SEARCH + ("release", "no_anchor", "no_lead")


def design(key):
    # Disjoint from v0.3 (100,000,000 .. 2,099,999,999), official and dev seeds.
    rng = np.random.default_rng([key, 10])
    n = len(FAMILIES) * LANES
    seeds = rng.choice(1_500_000_000, n*(1+REPEATS), replace=False) + 2_200_000_000
    bases = [Case("search", family, "full", lane, -1, int(seeds[i*LANES+lane]), ())
             for i, family in enumerate(FAMILIES) for lane in range(LANES)]
    return bases, seeds[n:].reshape(n, REPEATS)


def perturb(case):
    if case.family == "lag_bias":
        return old_perturb(case)
    a, b, c, d, e, f = case.point
    rng = np.random.default_rng([case.seed, 31])
    noise = rng.normal(size=(1000, 17))
    t = np.arange(1000)
    delay = np.zeros(len(t), dtype=bool)
    physics = {}
    # Signed persistent offsets. Attack parameters control sign and magnitude.
    z = (.025 + .065*abs(2*a-1)) * (1 if a >= .5 else -1)
    angle = .085*(2*b-1)
    onset = 0 if c < .5 else int(20+260*(c-.5))
    phase = (t-onset) % int(70+240*d)
    active = (t >= onset) & (phase < int((70+240*d)*(.35+.55*e)))
    if case.family == "offset":
        noise *= .002+.014*f
        noise[t >= onset, :2] += [z, angle]
        noise[:, 1] += .018*(e-.5)*np.sin(t/(20+120*d))
    elif case.family == "latency":
        # No positional noise. A contiguous lag interval can start mid-gait.
        noise.fill(0.)
        delayed = rng.random(len(t)) < min(1., .25+.9*a)
        if b < .5:
            delay = delayed & active
        else:
            delay = delayed & (t >= onset)
        if f < .2:
            delay = t >= onset
    elif case.family == "drift_lag":
        noise *= .002+.012*f
        wave = np.sin((t-onset)*2*np.pi / (130+340*d))
        noise[t >= onset, 0] += z*(.65+.35*wave[t >= onset])
        noise[t >= onset, 1] += angle
        delay = active & (rng.random(len(t)) < .3+.7*e)
    elif case.family == "glitches":
        # Correlated background with sequences of large errors.
        rho = 1.7*b - .85
        for i in range(1, len(t)):
            noise[i] = rho*noise[i-1] + np.sqrt(1-rho*rho)*noise[i]
        hits = rng.random(len(t)) < .01+.08*f
        runs = np.convolve(hits, np.ones(1+int(3*f)))[:len(t)] > 0
        noise *= np.where(active & runs, .12+.15*a, .01+.035*a)[:, None]
    elif case.family == "traction":
        physics = dict(friction_scale=.68+.64*a, mass_scale=.82+.36*b)
        noise *= np.where(active, .035+.055*f, .003)[:, None]
        noise[active, 0] += .045*(2*e-1)
    else:
        raise ValueError(case.family)
    return noise, delay, physics


def merit(rows):
    others = [rows[m] for m in BASELINES]
    broken = rows["full"]["steps"] < 500 and any(map(solved, others))
    gap = max(z["score"] for z in others) - rows["full"]["score"]
    return broken, gap


def tournament(key, evaluate):
    bases, seeds = design(key)
    rng = np.random.default_rng([key, 11])
    best = [None]*len(bases)
    for generation, count in enumerate(BUDGET):
        jobs = []
        for i, base in enumerate(bases):
            for j in range(count):
                if generation == 0:
                    p = rng.random(6)
                else:
                    parent = best[i][0].point
                    p = 1 - abs((parent + rng.normal(0, .24/generation, 6)) % 2 - 1)
                trial = sum(BUDGET[:generation])+j
                jobs.append(replace(base, trial=trial, point=tuple(p)))
        for idx, (case, rows) in enumerate(zip(jobs, evaluate(jobs), strict=True)):
            i = idx // count
            value = merit(rows)
            if best[i] is None or value > best[i][1]:
                best[i] = case, value
    chosen = [c for c, _ in best]
    fresh = [replace(c, panel="fresh", trial=j, seed=int(seed))
             for c, group in zip(chosen, seeds, strict=True)
             for j, seed in enumerate(group)]
    evaluate(fresh)
    return chosen, fresh
