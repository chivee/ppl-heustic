"""Tournament-side Walker2d simulation. The actor never receives the environment."""
import numpy as np

from robust.episode import make_env, stack_perturbations, play
from direct.policy import Walker
from response.policy import CompensatedWalker


def simulate(method, seed, tape):
    if method in ("raw", "threshold"):
        return play(method, seed, *tape)
    agent = {"direct": Walker, "v041": CompensatedWalker}[method]()
    obs_noise, delays, physics = tape
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=seed)
    try:
        o, _ = env.reset(seed=seed)
        agent_fn = agent.start()
        last = np.zeros(6)
        total = 0.
        for t in range(1000):
            action = agent_fn(o + obs_noise[t], t)
            o, r, done, timeout, _ = env.step(last if delays[t] else action)
            last = action
            total += float(r)
            if done or timeout:
                break
        if not np.isfinite(total):
            raise ValueError("invalid reward")
        return dict(score=total, steps=t+1)
    finally:
        env.close()
