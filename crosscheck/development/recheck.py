"""Re-rank the old median paths. The other 1791 proposals cannot change actions."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from causes.contest import FAMILIES, LANES, disturbance
from crosscheck.contest import run_candidate
from direct.score import insist
from outlook.score import verify


def jobs(log, paths):
    selected = {c for p in paths["median5"] for c in p}
    for i, (c, r) in enumerate(log.items(), 1):
        w = r["walker"]
        if c in selected and (w["events"] or w["trip"] >= 0):
            yield i, c


def task(pair):
    i, c = pair
    return i, run_candidate(c.seed, disturbance(c))


def report(log, paths, rows):
    records = {}
    for (i, c), (j, r) in zip(jobs(log, paths), rows, strict=True):
        insist(i == j, "order")
        records[c] = r

    def stats(gaps):
        return {
            "n": len(gaps),
            "mean": float(np.mean(gaps)),
            "worst": min(gaps),
            "wins": sum(v > 0 for v in gaps),
            "losses": sum(v < 0 for v in gaps),
        }

    def results(mode):
        def value(c):
            r = log[c]
            x = r["walker"]
            if c in records and (
                mode == "both"
                or (mode == "timing" and x["events"])
                or (mode == "phase" and x["trip"] >= 0)
            ):
                x = records[c]
            return x["score"] - r["median5"]["score"]

        gaps = [min(map(value, p)) for p in paths["median5"]]
        return {
            "all": stats(gaps),
            "per_family": {
                k: stats(gaps[i * LANES : (i + 1) * LANES]) for i, k in enumerate(FAMILIES)
            },
        }

    return {mode: results(mode) for mode in ("earlier", "timing", "phase", "both")}


if __name__ == "__main__":
    log, paths, _, _ = verify()
    with ProcessPoolExecutor(3) as pool:
        print(
            json.dumps(
                report(log, paths, pool.map(task, jobs(log, paths))), indent=2, allow_nan=False
            )
        )
