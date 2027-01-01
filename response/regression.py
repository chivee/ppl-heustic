"""Previously disclosed trajectories. No blind-test inference from this panel."""
from concurrent.futures import ProcessPoolExecutor
import csv
import sys
import numpy as np

from blind.challenge import rank, perturb as old_tape
from blind.score import ROOT, verify as old_verify
from robust.challenge import perturb
from robust.score import verify
from robust.episode import make_env, stack_perturbations
from response.policy import CompensatedWalker


def replay(job):
    panel, case, ref = job
    noise, delay, physics = (old_tape if panel == "nine" else perturb)(case)
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=case.seed)
    try:
        act = CompensatedWalker().start()
        o, _ = env.reset(seed=case.seed)
        score, last = 0., np.zeros(6)
        for t in range(1000):
            u = act(o + noise[t], t)
            o, r, done, timeout, _ = env.step(last if delay[t] else u)
            last, score = u, score+float(r)
            if done or timeout:
                break
        return panel, case.family, case.seed, score, t+1, ref
    finally:
        env.close()


if __name__ == "__main__":
    old, _, attacks, _, _ = old_verify(ROOT / "blind/results")
    with (ROOT / "robust/results/development.csv").open() as f:
        previous = {int(r["seed"]): float(r["score"]) for r in csv.DictReader(f)
                    if r["method"] == "full" and r["condition"] == "original"}
    records, _, fresh = verify()
    jobs = [("nine", c, previous[c.seed]) for c in attacks
            if c.target == "release" and rank(old[c], "release")[0]]
    jobs.extend(("v040", c, records[c]["full"]["score"]) for c in fresh)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("panel", "family", "seed", "score", "steps", "v040"))
    with ProcessPoolExecutor(4) as pool:
        writer.writerows(pool.map(replay, jobs))
