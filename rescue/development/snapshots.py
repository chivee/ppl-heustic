"""Create short development tasks near the first elevated risk event."""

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
from rescue.policy import DENSITY, MODELS


def crossings(r):
    # Same observable inputs and phase as density.examples, retaining the
    # timestamps for offline replay. No future fold labels are needed.
    for i, j in ((0, 3), (3, 0)):
        knee = r[:, 11 + j]
        cut = DENSITY["crossing"]
        hit = (
            (knee >= cut)
            & (np.roll(knee, 1) < cut)
            & (r[:, 12 + i] < -0.48)
            & (r[:, 10 + i] < -0.45)
            & (r[:, 12 + j] > 0.28)
            & (r[:, 9] > 0)
            & (np.arange(len(r)) > 80)
        )
        for t in np.flatnonzero(hit):
            yield t, r[t, [2, 3, 4, 5, 6, 10 + i, 11 + i, 10 + j, 11 + j, 24 + i, 25 + i, 25 + j]]


def tasks(directory):
    records = chain(frames(directory, "check"), frames(directory, "train"))
    for i, ((case, _), r) in enumerate(zip(chain(cases(), training()), records, strict=True)):
        for t, x in sorted(crossings(r), key=lambda pair: pair[0]):
            likelihood = []
            for m, q, ld in MODELS:
                d = x - m
                likelihood.append(-0.5 * (ld + 18 * np.log1p((d @ q @ d) / 6)))
            if likelihood[0] - likelihood[1] > 13:
                yield i, case, r, t
                break


def replay(task):
    i, case, r, t = task
    noise, delay, phys, switch = disturbance(case)
    env = stack_perturbations(make_env("Walker2d-v5"), phys, rng_seed=case.seed)
    try:
        env.reset(seed=case.seed)
        raw = env.unwrapped
        for k in range(t + 1):
            if switch and k == switch["onset"]:
                change(env, switch)
                phys = switch
            if k == t:
                np.testing.assert_allclose(raw.data.qpos[1:3], r[t, :2], rtol=0, atol=1e-11)
                # Two multipliers, qpos & qvel, index, episode length, time,
                # preceding command, one observation record, then tape.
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
                    np.c_[noise[t : t + 180], delay[t : t + 180]].ravel(),
                ]
            raw.data.ctrl[:] = r[k - int(delay[k]), 16:22] if k > 0 or not delay[k] else 0.0
            mujoco.mj_step(raw.model, raw.data, nstep=4)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay, tasks(args.directory)))
    np.savez(args.directory / "snapshots.npz", *rows)
    print(len(rows), "events")
