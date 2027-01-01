"""Post-hoc diagnostic on the first random burst trial. Reference never enters act()."""
import csv
from pathlib import Path
import sys

import numpy as np
from hl_audit.perturbations import stack_perturbations
from hl_audit.rollout import make_env

from blind.challenge import perturb
from blind.observer import WalkerPolicy
from blind.score import verify


def trace(folder):
    records, _, _, random, _ = verify(folder)
    case = random[0]
    noise, delay, physics = perturb(case)
    assert case.family == "burst" and not delay.any()
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=case.seed)
    rows = []
    act = WalkerPolicy().start()
    history = act.__self__
    try:
        clean, _ = env.reset(seed=case.seed)
        total = 0.
        for t, perturbation in enumerate(noise):
            observed = clean + perturbation
            action = act(observed, t)
            rows.append((t, clean[0], observed[0], history.last[0], np.sqrt(history.noise),
                         int(history.used[0]), int(history.dropped[0])))
            clean, reward, done, truncated, _ = env.step(action)
            total += float(reward)
            if done or truncated:
                break
    finally:
        env.close()
    expected = records[case]["release"]
    if total != expected["score"] or len(rows) != expected["steps"]:
        raise RuntimeError("trace does not reproduce the frozen rollout")
    return rows


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("step", "reference_z", "observed_z", "estimated_z", "sigma",
                     "using_history", "dropped_history"))
    writer.writerows(trace(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("blind/results")))
