"""Exploratory second adapter. The first adapter and its results are preserved."""
from concurrent.futures import ProcessPoolExecutor
import os
import csv
import sys
import numpy as np

from walker import (Adaptive, Evidence, Policy, CASES, make_env, CombinedOODWrapper,
                    stack_perturbations, run_episode)

# Select from these on the audit's three development seeds only.
MASKS = ((0,), (1,), (0, 1), (0, 1, 2, 5), (0, 1, 2, 3, 5, 6))
CONFIGS = [(mask, gain) for mask in MASKS for gain in (.1, .35)]


class Selective(Policy):
    def __init__(self, method, config):
        super().__init__(method)
        mask, self.gain = CONFIGS[config]
        self.idx = np.asarray(mask)

    def __call__(self, obs, step):
        state = obs.copy()
        if self.prev is not None and self.method != 'raw':
            delta = .004 * (self.prev[9:] + obs[9:])
            # Residual of torso height and pitch. Avoid joints hitting speed caps.
            error = obs[:2] - self.prev[:2] - delta[:2]
            log_ratio = 2*np.log(.04/.004) - .5*(error @ error)*(.004**-2 - .04**-2)
            ratio = np.exp(max(-14., log_ratio))
            if self.method == 'predict':
                clean = False
            elif self.method == 'threshold':
                clean = ratio >= 1.
            else:
                ev = Evidence(np.array([ratio]), np.ones((1, 1)), np.zeros((1, 1)))
                _, q = ev.update(.75) if self.method == 'reset' else self.agent.step(ev)
                clean = q[0] >= .5
            if not clean:
                self.gated += 1
                i = self.idx
                pred = self.filtered[i] + delta[i]
                state[i] = pred + self.gain*(obs[i]-pred)
        self.filtered = state
        self.prev = obs.copy()
        return self.controller(state[None], step)[0]


def run(task):
    config, seed, condition, method = task
    base = make_env("Walker2d-v5")
    cfg = CASES[condition]
    env = (CombinedOODWrapper(base, rng_seed=seed) if cfg is None
           else stack_perturbations(base, cfg, rng_seed=seed))
    try:
        p = Selective(method, config)
        ep = run_episode(env, p, seed=seed, max_steps=1000)
        return config, seed, condition, method, ep.return_, ep.length, p.gated
    finally:
        env.close()


if __name__ == '__main__':
    if len(sys.argv) == 1:
        tasks = [(i, s, c, "adaptive") for i in range(len(CONFIGS))
                 for s in (0, 1, 2) for c in CASES]
    else:
        tasks = [(int(sys.argv[1]), s, c, m) for s in range(62001, 62065)
                 for c in CASES for m in ("raw", "predict", "threshold", "reset", "adaptive")]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("config", "seed", "condition", "method", "return", "steps", "gated"))
    with ProcessPoolExecutor(int(os.getenv("WORKERS", "3"))) as pool:
        for i, row in enumerate(pool.map(run, tasks), 1):
            out.writerow(row)
            if i % 100 == 0:
                sys.stdout.flush()
                print(i, '/', len(tasks), file=sys.stderr)
