"""Fit context values from paired, completed historical rollouts, offline only."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from balance.policy import Balance
from balance.safety import Guard
from balance.score import verify
from causes.world import change, disturbance, make_env, stack_perturbations
from direct.score import insist
from outlook.evidence import History, context

ROOT = Path(__file__).resolve().parents[1]


class Probe(Guard):
    def __init__(self):
        super().__init__()
        self.history = History()

    def protect(self, agent, o, t, base):
        self.history.observe(o, agent.mass.pdf, agent.noise)
        return super().protect(agent, o, t, base)

    def trigger(self, t, f, agent, proactive=True):
        cue = super().trigger(t, f, agent, proactive)
        if cue:
            self.group = context(
                t, cue[0], f, agent.noisy, agent.mass.late, self.history.persistent
            )
        return cue


class Capture(Balance):
    def _begin(self, o):
        super()._begin(o)
        self.guard = Probe()


def extract(job):
    c, rows = job
    w = rows["walker"]
    t, k, q = w["events"][0]
    noise, delay, physics, event = disturbance(c)
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=c.seed)
    act = Capture().start()
    a = act.__self__
    try:
        obs, _ = env.reset(seed=c.seed)
        last = np.zeros(6)
        for j in range(t + 1):
            if event and j == event["onset"]:
                change(env, event)
            u = act(obs + noise[j], j)
            if j == t:
                break
            obs, _, done, tr, _ = env.step(last if delay[j] else u)
            insist(not (done or tr), "premature end")
            last = u
        insist(a.guard.events == [(t, k, q)], "different intervention")
        return a.guard.group, c.seed, w["score"] - rows["median5"]["score"]
    finally:
        env.close()


def estimate(data):
    groups = defaultdict(dict)
    for group, seed, d in data:
        by_seed = groups[group]
        by_seed[seed] = min(d, by_seed.get(seed, d))
    table = {}
    for name, group in sorted(groups.items()):
        d = np.array(list(group.values()))
        # A unit loss costs twice as much as a unit gain. The base measure
        # supplies a pair of symmetric, modest outcomes in every context.
        samples = np.r_[d, -300.0, 300.0]
        u = np.where(samples < 0.0, 2.0 * samples, samples)
        table[name] = {
            "n": len(d),
            "wins": int(sum(d > 0)),
            "mean": d.mean(),
            "worst": d.min(),
            "utility": u.mean(),
        }
    return table


def jobs(log):
    for c, row in log.items():
        w = row["walker"]
        if w["events"] and w["trip"] < 0:
            yield c, row


if __name__ == "__main__":
    log, *_ = verify()
    with ProcessPoolExecutor(4) as pool:
        print(json.dumps(estimate(pool.map(extract, jobs(log))), indent=2, allow_nan=False))
