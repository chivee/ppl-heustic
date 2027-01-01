"""Free-swing check ablation on *previously published* pure-delay cases only."""
from concurrent.futures import ProcessPoolExecutor
import csv
import sys

import numpy as np
from robust import score as mixed
from response import score as late
from response import study
from direct.attack import tape
from direct.policy import Walker
from direct.rollout import make_env, stack_perturbations


class WithoutAnkle(Walker):
    def _response(self, o, step):
        pass


def play(case, actor):
    noise, delay, physics = tape(case)
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=case.seed)
    try:
        act = actor.start()
        obs, _ = env.reset(seed=case.seed)
        last = np.zeros(6)
        total = 0.
        first = None
        for t in range(1000):
            u = act(obs + noise[t], t)
            if first is None and act.__self__.active:
                first = t
            obs, reward, done, timeout, _ = env.step(last if delay[t] else u)
            last = u
            total += float(reward)
            if done or timeout:
                break
        return first, total, t+1
    finally:
        env.close()


def compare(case):
    onset = np.flatnonzero(tape(case)[1])
    return (case.family, case.seed, onset[0] if len(onset) else None,
            *play(case, Walker()), *play(case, WithoutAnkle()))


if __name__ == "__main__":
    _, _, first = mixed.verify()
    _, _, second = late.verify(study.ROOT / "results")
    cases = [c for c in first if c.family == "latency"] + second
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("family", "seed", "onset", "trigger", "return", "steps",
                  "without_trigger", "without_return", "without_steps"))
    with ProcessPoolExecutor(2) as pool:
        out.writerows(pool.map(compare, cases))
