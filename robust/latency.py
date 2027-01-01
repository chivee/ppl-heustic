"""Post-hoc diagnosis. Observe the frozen player's state without feeding back labels."""
import csv
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np

from robust.challenge import perturb
from robust.episode import make_env, stack_perturbations, CompensatedWalker
from robust.score import verify


def diagnose(item):
    case, ref = item
    noise, delay, physics = perturb(case)
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=case.seed)
    act = CompensatedWalker().start()
    state = act.__self__
    first_lead, changed, peak = None, None, 0.
    try:
        obs, _ = env.reset(seed=case.seed)
        last, score = np.zeros(6), 0.
        for t in range(1000):
            command = act(obs + noise[t], t)
            peak = max(peak, state.lag)
            if state.disturbed and changed is None:
                changed = t
            if t and state.disturbed and (state.missed_start or t < state.lead_until):
                if first_lead is None:
                    first_lead = t
            obs, r, done, timeout, _ = env.step(last if delay[t] else command)
            score += float(r)
            last = command
            if done or timeout:
                break
    finally:
        env.close()
    if ref["full"] != dict(score=score, steps=t+1):
        raise RuntimeError("trace mismatch")
    lagged = np.flatnonzero(delay[:t+1])
    return (case.seed, case.lane, case.trial, t+1, len(lagged),
            lagged[0] if len(lagged) else None, changed, first_lead, peak,
            score, ref["raw"]["score"], ref["threshold"]["score"])


if __name__ == "__main__":
    seen, _, fresh = verify()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("seed", "lane", "trial", "steps", "delayed_commands", "first_delay",
                  "first_disturbed", "first_lead", "peak_lag", "score", "raw", "threshold"))
    with ProcessPoolExecutor(4) as pool:
        out.writerows(pool.map(diagnose, [(c, seen[c]) for c in fresh if c.family == "latency"]))
