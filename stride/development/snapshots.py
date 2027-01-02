"""Replay the development commands to collect short-horizon training states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import mujoco
import numpy as np

from causes.contest import disturbance
from causes.world import change, make_env, stack_perturbations
from rescue.development.density import frames
from rescue.development.streams import cases, training


def cache(task):
    i, c, r, t = task
    noise, delay, phys, switch = disturbance(c)
    env = stack_perturbations(make_env("Walker2d-v5"), phys, rng_seed=c.seed)
    try:
        env.reset(seed=c.seed)
        raw = env.unwrapped
        for k in range(t):
            if switch and k == switch["onset"]:
                change(env, switch)
                phys = switch
            raw.data.ctrl[:] = r[k - int(delay[k]), 16:22] if k > 0 or not delay[k] else 0.0
            mujoco.mj_step(raw.model, raw.data, nstep=4)
        assert abs(raw.data.qpos[1:3] - r[t, :2]).max() < 1e-11
        return np.r_[
            phys.get("friction_scale", 1.0),
            phys.get("mass_scale", 1.0),
            raw.data.qpos,
            raw.data.qvel,
            i,
            len(r),
            t,
            r[t - 1, 16:22],
            r[t],
            np.c_[noise[t:], delay[t:]].ravel(),
        ]
    finally:
        env.close()


def corpus(path):
    return zip(
        chain(cases(), training()), chain(frames(path, "check"), frames(path, "train")), strict=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    jobs = [(i, c, r, 405) for i, ((c, _), r) in enumerate(corpus(args.directory)) if len(r) > 405]
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(cache, jobs))
    np.save(args.directory / "env.npy", np.array(out))
    print(len(out))
