"""Score the evidence at old decision points, before any alternative action."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cadence.model import LOG_THREE
from cadence.model import trend as measure_trend
from cadence.policy import Cadence
from causes.contest import CONTROLS
from causes.world import change, disturbance, make_env, stack_perturbations
from direct.score import insist
from plateau.score import verify


def relevant(w):
    return w["trip"] >= 0 or (w["events"] and w["opportunity"] == "drop")


def measure(job):
    i, c, w = job
    noise, delay, physics, switch = disturbance(c)
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=c.seed)
    end = w["trip"] if w["trip"] >= 0 else w["events"][0][0]
    act = Cadence().start()
    a = act.__self__
    bins = np.zeros((2, 4), dtype=int)
    previous = np.zeros(4, dtype=int)
    try:
        obs, _ = env.reset(seed=c.seed)
        last = np.zeros(6)
        for t in range(end + 1):
            if switch and switch["onset"] == t:
                change(env, switch)
            u = act(obs + noise[t], t)
            if a.timing is None or t == end:
                if t:
                    bins[int(delay[t - 1])] += a.bins - previous
                previous = a.bins.copy()
            if t == end:
                break
            obs, _, done, tr, _ = env.step(last if delay[t] else u)
            insist(not (done or tr), "changed prefix")
            last = u
        insist(
            a.timing is not None and a.fit == w["fit"] and a.support == w["support"],
            "decision not reproduced",
        )
        reason = []
        if w["trip"] >= 0:
            if a.timing[2] > LOG_THREE:
                reason.append("lag")
            if a.trend is not None and a.trend > LOG_THREE:
                reason.append("drift")
        elif a.timing[1] < 0.9:
            reason.append("drop")
        insist(bool(reason) == (a.trip < 0 and not a.guard.events), "decision mismatch")
        early = measure_trend(a.history.height, a.fit) if a.fit and a.trend is None else None
        return i, c.family, reason, a.timing, a.trend, bins, int(sum(delay[:end])), early
    finally:
        env.close()


def run():
    log, paths, _best, _ = verify()
    rows = list(log)
    jobs = [(i, c, log[c]["walker"]) for i, c in enumerate(rows, 1) if relevant(log[c]["walker"])]
    counts = np.zeros((2, 4), dtype=int)
    changed = {}
    short = []
    gates = defaultdict(lambda: [0, 0])
    with ProcessPoolExecutor(3) as pool:
        for i, f, why, timing, trend, bins, n, early in pool.map(measure, jobs):
            if early is not None:
                c = rows[i - 1]
                short.append(
                    {
                        "line": i,
                        "family": f,
                        "frames": 210 - log[c]["walker"]["fit"][0],
                        "trend": early,
                        "gain_if_rejected": log[c]["median5"]["score"] - log[c]["walker"]["score"],
                    }
                )
            counts += bins
            gates[f][0] += 1
            if why:
                gates[f][1] += 1
                c = rows[i - 1]
                d = log[c]["median5"]["score"] - log[c]["walker"]["score"]
                changed[c] = {
                    "line": i,
                    "family": f,
                    "why": why,
                    "timing": timing,
                    "trend": trend,
                    "delayed": n,
                    "gain": d,
                }

    def rerank(m, mode):
        def delta(c):
            margin = log[c]["walker"]["score"] - log[c][m]["score"]
            if c in changed and (mode == "all" or mode in changed[c]["why"]):
                margin += changed[c]["gain"]
            return margin

        return sum(min(map(delta, path)) for path in paths[m]) / len(paths[m])

    return {
        "n": len(jobs),
        "short": short,
        "bins": counts.tolist(),
        "candidates_and_vetoes": dict(gates),
        "changes": list(changed.values()),
        "fixed_paths": {
            m: {mode: rerank(m, mode) for mode in ("previous", "drop", "drift", "lag", "all")}
            for m in CONTROLS
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
