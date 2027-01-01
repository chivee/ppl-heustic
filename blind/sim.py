"""Evaluator side only. Each method gets its own world and exactly the same tape."""
import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d
from hl_audit.rollout import make_env
from hl_audit.perturbations import stack_perturbations
from torso import Selective

from blind.observer import WalkerPolicy
from blind.challenge import LIMIT, METHODS, TARGETS, perturb


def player(name):
    if name == "raw":
        raw = Walker2d()
        return lambda o, t: raw(o[None], t)[0], None
    if name in ("threshold", "predict"):
        p = Selective(name, 1)
        p.on_reset()
        return p, None
    act = WalkerPolicy(name).start()
    return act, act.__self__


def episode(method, seed, noise, delay, physics):
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=seed)
    try:
        act, policy = player(method)
        obs, _ = env.reset(seed=seed)
        last = np.zeros(6)
        score, filtered, dropped = 0., 0, 0
        for t in range(LIMIT):
            action = act(obs + noise[t], t)
            if policy is not None:
                filtered += int(policy.used.any())
                dropped += int(policy.dropped.any())
            obs, reward, done, truncated, _ = env.step(last if delay[t] else action)
            last = action
            score += float(reward)
            if done or truncated:
                break
        if not np.isfinite(score):
            raise ValueError("non-finite score")
        return dict(score=score, steps=t+1, filtered=filtered, dropped=dropped)
    finally:
        env.close()


def simulate(case):
    tape = perturb(case)
    methods = TARGETS if case.panel == "search" else METHODS
    return {name: episode(name, case.seed, *tape) for name in methods}
