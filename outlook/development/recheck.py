"""Re-rank Balance's fixed eight-point median attacks. No new search."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from balance.score import verify
from causes.contest import FAMILIES, LANES, disturbance
from direct.score import insist
from outlook.contest import run_candidate
from outlook.score import audit


def task(pair):
    n, c, r = pair
    y = run_candidate(c.seed, disturbance(c), trace=c.trial < 4)
    audit(c, "walker", y, r)
    return [n, y]


def jobs(log, paths):
    p = {c for y in paths["median5"] for c in y}
    for i, (c, r) in enumerate(log.items()):
        w = r["walker"]
        # Any first change of action requires a route or an alarm in Balance.
        if c in p and (w["trip"] >= 0 or w["events"]):
            yield i, c, r


def summarize(log, paths, results):
    scores = {}
    for (i, c, r), (n, y) in zip(jobs(log, paths), results, strict=True):
        insist(i == n, "order")
        audit(c, "walker", y, r)
        scores[c] = y["score"]

    def delta(c):
        r = log[c]
        return scores.get(c, r["median5"]["score"]) - r["median5"]["score"]

    gaps = np.array([min(map(delta, p)) for p in paths["median5"]])

    def stats(x):
        return {
            "n": len(x),
            "mean": float(x.mean()),
            "worst": float(x.min()),
            "wins": int(sum(x > 0)),
            "losses": int(sum(x < 0)),
        }

    return {
        "rerun": len(scores),
        "all": stats(gaps),
        "families": {k: stats(a) for k, a in zip(FAMILIES, gaps.reshape(-1, LANES), strict=True)},
    }


if __name__ == "__main__":
    log, paths, _, _ = verify()
    with ProcessPoolExecutor(4) as pool:
        report = summarize(log, paths, pool.map(task, jobs(log, paths)))
    print(json.dumps(report, indent=2, allow_nan=False))
