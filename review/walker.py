"""Independent transfer test on EZfan/hl-policy-audit, Exp 4A Walker2d slice."""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive import Adaptive, Evidence

from hl_audit.perturbations import CombinedOODWrapper, stack_perturbations
from hl_audit.rollout import make_env, run_episode

CASES = {
    "nominal": {},
    "obs_noise_0.05": {"obs_noise_std": .05},
    "delay_1": {"action_delay": 1},
    "combined": None,
}
METHODS = ('raw', 'ema70', 'predict', 'threshold', 'reset', 'single02', 'adaptive')


class Policy:
    def __init__(self, method):
        self.controller = Walker2d()
        self.method = method

    def on_reset(self):
        self.prev = None
        self.filtered = None
        self.agent = Adaptive((.02,)) if self.method == 'single02' else Adaptive()
        self.gated = 0

    def __call__(self, obs, step):
        state = obs.copy()
        if self.prev is not None and self.method != 'raw':
            if self.method == 'ema70':
                state = .7 * obs + .3 * self.filtered
            else:
                # Gym Walker2d: 8 positions and 9 velocities (first is forward
                # speed). Predict displacement by trapezoidal integration.
                delta = .004 * (self.prev[9:] + obs[9:])
                residual = obs[:8] - self.prev[:8] - delta
                # Robust median downweights individual joints at the velocity cap.
                r = np.partition(abs(residual), 3)[3]
                # Proxy likelihood for the residual under clean vs noisy sensing.
                log_bf = np.log(.04/.004) - .5*r*r*(.004**-2 - .04**-2)
                bf = np.exp(max(-14., log_bf))
                if self.method == 'predict':
                    clean = False
                elif self.method == 'threshold':
                    clean = bf >= 1
                else:
                    ev = Evidence(np.array([bf]), np.ones((1, 1)), np.zeros((1, 1)))
                    if self.method == 'reset':
                        _, belief = ev.update(.75)
                    else:
                        _, belief = self.agent.step(ev)
                    clean = belief[0] >= .5
                if not clean:
                    self.gated += 1
                    # Keep velocity inputs fresh. Do not integrate a saturated
                    # channel over long windows when actual speed is unobserved.
                    pred = self.filtered[:8] + delta
                    clipped = np.maximum(abs(obs[9:]), abs(self.prev[9:])) > 9.8
                    gain = np.where(clipped, .65, .25)
                    state[:8] = pred + gain * (obs[:8] - pred)
        self.prev = obs.copy()
        self.filtered = state
        return self.controller(state.reshape(1, -1), step)[0]


def run_one(task):
    seed, condition, method = task
    base = make_env("Walker2d-v5")
    cfg = CASES[condition]
    if cfg is None:
        env = CombinedOODWrapper(base, rng_seed=seed)
    else:
        env = stack_perturbations(base, cfg, rng_seed=seed)
    try:
        controller = Policy(method)
        ep = run_episode(env, controller, seed=seed, max_steps=1000)
        return seed, condition, method, ep.return_, ep.length, controller.gated
    finally:
        env.close()


if __name__ == "__main__":
    jobs = [(s, c, m) for s in [*range(100,110), *range(51001,51065)]
            for c in CASES for m in METHODS]
    with ProcessPoolExecutor(int(os.getenv("WORKERS", "4"))) as pool:
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "condition", "method", "return", "steps", "gated"))
        for i, row in enumerate(pool.map(run_one, jobs), 1):
            out.writerow(row)
            if i % 140 == 0:
                sys.stdout.flush()
                print(i, "/", len(jobs), file=sys.stderr)
