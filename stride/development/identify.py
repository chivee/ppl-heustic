"""Offline system identification and periodic finite-horizon feedback. No simulator at runtime."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


def trajectory(seed):
    from envpool.mujoco.gym.heuristic import Walker2d

    env = gym.make("Walker2d-v5")
    o, _ = env.reset(seed=int(seed))
    act = Walker2d()
    out = []
    try:
        for t in range(1000):
            u = act(o[None], t)[0]
            out.append(np.r_[o, u, env.unwrapped.data.qvel])
            o, _r, done, tr, _ = env.step(u)
            if done or tr:
                break
        return np.asarray(out)
    finally:
        env.close()


def cycles(index):
    x = trajectory(321300 + index)
    y = x[400:]
    seq = []
    for side in (0, 3):
        j = 3 + side
        hit = np.flatnonzero((y[1:, j] > -1.5) & (y[:-1, j] <= -1.5))
        t = hit + (-1.5 - y[hit, j]) / (y[hit + 1, j] - y[hit, j])
        for u, v in itertools.pairwise(t):
            if not 66 <= v - u <= 72:
                continue
            a = np.arange(69) * (v - u) / 69 + u
            b = np.column_stack([np.interp(a, np.arange(len(y)), r) for r in y.T])
            if side:
                for i in (2, 11, 17, 26):
                    b[:, i : i + 6] = np.roll(b[:, i : i + 6], 3, axis=1)
            seq.append(b)
    return np.array(seq)


def fit(ref, scale=1.0, n=240):
    rng = np.random.default_rng(4581)
    inputs = (
        rng.normal(size=(69, n, 23))
        * np.r_[
            scale
            * np.array(
                [0.026, 0.052] + [0.063, 0.076, 0.097] * 2 + [0.49, 0.43, 1.6] + [1.8, 2.8, 3.2] * 2
            ),
            [0.29] * 6,
        ]
    )
    ys = np.empty((69, n, 17))
    with gym.make("Walker2d-v5") as env:
        env.reset(seed=81)
        d, m = env.unwrapped.data, env.unwrapped.model
        for i, r in enumerate(ref):
            for v, y in zip(inputs[i], ys[i]):
                d.qpos[1:] = r[:8] + v[:8]
                d.qpos[0] = 0
                d.qvel[:] = r[23:] + v[8:17]
                d.ctrl[:] = np.clip(r[17:23] + v[17:], -1.0, 1.0)
                v[17:] = d.ctrl[:] - r[17:23]
                d.qacc_warmstart[:] = 0.0
                mujoco.mj_step(m, d, nstep=4)
                y[:8] = d.qpos[1:]
                y[8:] = d.qvel
    X = inputs - inputs.mean(1, keepdims=True)
    Y = ys - ys.mean(1, keepdims=True)
    return np.array([np.linalg.lstsq(a, b, rcond=None)[0].T for a, b in zip(X, Y)])


def lqr(ref, model, u=0.18, discount=0.99, cs=0.0, qw=1):
    Q = np.diag(
        1.0
        / np.array([0.08, 0.16] + [0.18, 0.23, 0.30] * 2 + [1.3, 1.2, 3.7] + [5.0, 6.0, 8.0] * 2)
        ** 2
    )
    Q[:2] *= qw
    Q[8:11] *= qw
    P = Q.copy()
    K = np.zeros((69, 6, 17))
    for i in range(5 * 69 - 1, -1, -1):
        j = i % 69
        a = model[j, :, :17]
        b = model[j, :, 17:]
        H = np.diag(1 + cs * np.clip((np.abs(ref[j, 17:23]) - 0.7) / 0.3, 0, 1)) / u**2
        P *= discount
        k = -np.linalg.solve(b.T @ P @ b + H, b.T @ P @ a)
        K[j] = k
        P = Q + a.T @ P @ (a + b @ k)
        P = (P + P.T) * 0.5
    return K


def identify():
    with ProcessPoolExecutor(4) as pool:
        records = np.concatenate(list(pool.map(cycles, range(24))))
    ref = records.mean(0)
    dynamics = fit(ref, 1.0, 450)
    gains = lqr(ref, dynamics, 0.13)
    return ref[:, :23], gains


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    reference, gains = identify()
    np.savez(args.output, reference=reference, gains=gains)
