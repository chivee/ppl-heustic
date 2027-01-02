"""Cross-entropy search over feedback and mixture parameters using past episodes only."""

import argparse
import tempfile
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from direct.development import tune

ROOT = Path(__file__).resolve().parent


def build():
    with (
        tempfile.TemporaryDirectory() as d,
        gym.make("Walker2d-v5") as env,
        patch.object(tune, "HERE", ROOT),
    ):
        f = tune.build(d, env)

    def ev(tasks, params):
        with patch.object(tune, "panel", return_value=tasks):
            return f("batch", 0, params)

    return ev


def coefficients(model):
    # The nine diagnostic velocity columns in the development array
    # never enter the approximator.
    ref = np.c_[model["reference"], np.zeros((69, 9))]
    return np.r_[ref.ravel(), model["gains"].ravel()]


def start():
    return np.array(
        [
            1.0,
            0.3,
            0.065,
            1.0,
            0.016,
            0.32,
            0.60,
            0.72,
            1.0,
            0.70,
            0.95,
            0.96,
            0.87,
            0.88,
            0.85,
            0.004,
            0.009,
            0.026,
            0.003,
            -0.002,
            0.61,
            0.99,
            0.015,
            0.04,
        ]
    )


sig = np.array(
    [
        0.35,
        0.32,
        0.025,
        0.42,
        0.012,
        0.24,
        0.27,
        0.115,
        0.1,
        0.34,
        0.067,
        0.085,
        0.11,
        0.12,
        0.12,
        0.006,
        0.010,
        0.027,
        0.009,
        0.017,
        0.27,
        0.08,
        0.058,
        0.16,
    ]
)


def params(x):
    y = x * sig + start()
    y[:, 2] = np.clip(y[:, 2], 0.017, 0.24)
    y[:, 3:5] = np.maximum(0.0, y[:, 3:5])
    y[:, 7] = np.clip(y[:, 7], 0.20, 1.0)
    return y


def run(path, model, n=84, seed=61):
    data = np.load(path / "env.npy")
    if data.shape != (1298, 59 + 18 * 595):
        raise ValueError(data.shape)
    tr = [r for r in data if r[20] >= 474]
    check = [r for r in data if r[20] < 474]
    dev = np.random.default_rng(152)
    test = [g[j] for g in (tr, check) for j in dev.choice(len(g), 30, replace=False)]
    tail = coefficients(model)
    ev = build()
    rng = np.random.default_rng(seed)
    center = np.zeros(24)
    cov = np.eye(24)
    path_vector = np.zeros(24)
    for i in range(n):
        z = rng.multivariate_normal(np.zeros(24), cov, size=14)
        z[0] = 0.0
        step = 0.76 - 0.46 * i / n
        arr = params(center + step * z)
        tasks = [tr[j] for j in rng.choice(len(tr), size=10, replace=False)]
        p = np.array([np.r_[a, tail] for a in arr])
        y = ev(tasks, p)
        score = y[:, :, 0] + 3 * y[:, :, 1]
        obj = 0.48 * score.mean(1) + 0.52 * np.sort(score, axis=1)[:, :3].mean(1)
        elite = z[np.argsort(-obj)[:4]]
        move = elite.mean(0)
        path_vector = 0.68 * path_vector + 0.63 * move
        cov = (
            0.94 * cov
            + 0.041 * elite.T @ elite / len(elite)
            + 0.019 * np.outer(path_vector, path_vector)
        )
        center += step * 0.78 * move
        if i % 8 == 0 or i == n - 1:
            check_scores = ev(test, p[:1])[0]
            print(i, check_scores.mean(0), sum(check_scores[:, 1] == 310), flush=True)
        yield arr[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--rerun", action="store_true")
    args = p.parse_args()
    folder = args.directory
    with np.load(folder / "system.npz") as model:
        centers = np.load(ROOT / "centers.npy")
        if args.rerun:
            recomputed = np.array(list(run(folder, model)))
            np.save(folder / "centers.npy", recomputed)
            np.testing.assert_array_equal(recomputed, centers)
        np.savez(
            folder / "cycle.npz", reference=model["reference"], gains=model["gains"], mix=centers[8]
        )
