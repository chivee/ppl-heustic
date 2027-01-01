"""Evaluation only. All policies see the same input interface and perturbation tape."""
import numpy as np

from blind.sim import make_env, stack_perturbations, player
from robust.policy import CompensatedWalker


def play(name, seed, noise, delay, physics):
    if name in ("raw", "threshold", "release"):
        act, _ = player(name)
    else:
        act = CompensatedWalker(name).start()
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=seed)
    try:
        obs, _ = env.reset(seed=seed)
        last, score = np.zeros(6), 0.
        for t in range(1000):
            command = act(obs + noise[t], t)
            obs, reward, end, timeout, _ = env.step(last if delay[t] else command)
            score += float(reward)
            last = command
            if end or timeout:
                break
        if not np.isfinite(score):
            raise ValueError("nonfinite return")
        return {"score": score, "steps": t+1}
    finally:
        env.close()
