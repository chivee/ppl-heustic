"""Regression on the previously published four-condition panel. Excluded from blind tests."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np
from walker import CASES, CombinedOODWrapper, make_env, run_episode, stack_perturbations

from blind.observer import WalkerPolicy

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(62001, 62065)


def run(task):
    seed, condition = task
    base = make_env("Walker2d-v5")
    cfg = CASES[condition]
    env = (CombinedOODWrapper(base, rng_seed=seed) if cfg is None
           else stack_perturbations(base, cfg, rng_seed=seed))
    try:
        episode = run_episode(env, WalkerPolicy().start(), seed=seed, max_steps=1000)
        return seed, condition, "release", episode.return_, episode.length
    finally:
        env.close()


def compare(source):
    scores = {}
    for file in (ROOT / "review/torso.csv", source):
        with file.open() as f:
            for r in csv.DictReader(f):
                k = (int(r["seed"]), r["condition"], r["method"])
                if k in scores:
                    raise ValueError(k)
                scores[k] = float(r["return"])
    methods = ("raw", "threshold", "adaptive", "release")
    print("case", *methods)
    for c in CASES:
        a = [[scores[s, c, m] for m in methods] for s in SEEDS]
        print(c, *np.mean(a, axis=0).round(2))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        compare(Path(sys.argv[1]))
    else:
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "condition", "method", "return", "steps"))
        with ProcessPoolExecutor(2) as pool:
            out.writerows(pool.map(run, [(s, c) for s in SEEDS for c in CASES]))
