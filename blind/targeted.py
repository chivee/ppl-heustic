"""Exploratory intervals and counterexamples for attacks aimed at release alone."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from blind.score import ROOT, verify
from blind.challenge import LANES, REPEATS, FAMILIES, rank, solved


def targeted(replay=False):
    seen, _, attacks, _, _ = verify(ROOT / "blind/results")
    subset = [c for c in attacks if c.target == "release"]
    methods = ["raw", "threshold", "fixed"]
    delta = np.array([[seen[c]["release"]["score"] - seen[c][m]["score"] for m in methods]
                      for c in subset])
    groups = delta.reshape(len(FAMILIES), LANES, REPEATS, len(methods)).mean(axis=2)
    rng = np.random.default_rng(314159)
    boot = np.zeros((20000, len(methods)))
    for family in groups:
        boot += family[rng.integers(LANES, size=(len(boot), LANES))].mean(axis=1)/len(groups)
    ci = np.quantile(boot, [.025, .975], axis=0)
    contrasts = {m: dict(delta=delta[:, i].mean(), ci95=ci[:, i].tolist())
                 for i, m in enumerate(methods)}
    cases = [c for c in subset if rank(seen[c], "release")[0]]
    if replay:
        from blind.sim import simulate
        with ProcessPoolExecutor(4) as pool:
            for case, actual in zip(cases, pool.map(simulate, cases), strict=True):
                if actual != seen[case]:
                    raise ValueError(f"replay mismatch {case}")
    examples = [dict(family=c.family, lane=c.lane, trial=c.trial, seed=c.seed,
                     steps=seen[c]["release"]["steps"],
                     witnesses=[m for m in ("raw", "threshold", "predict") if solved(seen[c][m])])
                for c in cases]
    return dict(exploratory=contrasts, failures=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    print(json.dumps(targeted(parser.parse_args().replay), indent=2))
