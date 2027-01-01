"""Regression on the eight previously disclosed counterexamples."""
from concurrent.futures import ProcessPoolExecutor
import csv
import sys

import numpy as np

from robust import challenge, score
from response import study
from response.score import verify
from direct.rollout import simulate


def evaluate(job):
    c, origin, rows = job
    tape = (challenge.perturb(c) if origin == "v040" else
            (np.zeros((1000, 17)), study.tape(c), {}))
    prev = rows["full"] if origin == "v041" else simulate("v041", c.seed, tape)
    new = simulate("direct", c.seed, tape)
    return (origin, c.family, c.seed, rows["raw"]["score"], rows["threshold"]["score"],
            rows["full"]["score"], rows["full"]["steps"], prev["score"], prev["steps"],
            new["score"], new["steps"])


if __name__ == "__main__":
    jobs = []
    for source, (records, _, panel) in (
            ("v040", score.verify()), ("v041", verify(study.ROOT / "results"))):
        jobs.extend((c, source, records[c]) for c in panel if challenge.merit(records[c])[0])
    if len(jobs) != 8:
        raise ValueError("unexpected number of previous failures")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("origin", "family", "seed", "raw", "threshold", "original", "original_steps",
                  "v041", "v041_steps", "direct", "steps"))
    with ProcessPoolExecutor(4) as pool:
        out.writerows(pool.map(evaluate, jobs))
