"""Rebuild the two-phase pulse by derivative-free local search. Offline only."""

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from direct.development import tune

HERE = Path(__file__).resolve().parent


def search(train, valid, evaluate, rounds=82):
    rng = np.random.default_rng(301)
    mu = np.zeros(24)
    mu[:3] = [4, 5, 3]
    mu[3:6] = 0.32
    sig = np.repeat([1.5, 0.33, 0.64], [3, 3, 18])
    cov = np.eye(len(mu))
    for i in range(rounds):
        z = rng.multivariate_normal(np.zeros(24), cov, size=16)
        step = 0.95 - 0.63 * i / rounds
        z[0] = 0.0
        p = mu + step * z * sig
        p[:, :3] = np.maximum(0, np.round(p[:, :3]))
        p[:, 3:6] = np.clip(p[:, 3:6], -0.6, 1.25)
        fit = [train[j] for j in rng.choice(len(train), size=9, replace=False)]
        y = evaluate(fit, p)
        obj = (y[:, :, 1] + 0.036 * y[:, :, 0]).mean(1)
        keep = np.argsort(-obj)[:5]
        elite = z[keep]
        cov = 0.92 * cov + 0.08 * elite.T @ elite / len(elite)
        mu += step * 0.85 * sig * elite.mean(0)
        row = {
            "round": i,
            "center": p[0].tolist(),
            "batch": [int(r[20]) for r in fit],
            "objective": obj.tolist(),
        }
        if i % 12 == 11 or i == rounds - 1:
            row["check_score_steps"] = evaluate(valid, p[:1])[0].mean(0).tolist()
        yield row


def export(center):
    p = np.array(center)
    if p[2] != 0:
        raise ValueError("Third phase is not empty")
    return {
        "frames": p[:2].astype(int).tolist(),
        "gain": (1 - p[3:5]).tolist(),
        "bias": p[6:18].reshape(2, 6).tolist(),
    }


def rebuild(directory):
    with np.load(directory / "snapshots.npz") as f:
        snapshots = [r for r in f.values() if r[22] < 960]
    for r in snapshots:
        if len(r) < 59 + 18 * min(120, 1000 - int(r[22])):
            raise ValueError("Insufficient future tape")
    train = [r for r in snapshots if r[20] >= 474]
    valid = [r for r in snapshots if r[20] < 474]
    if (len(train), len(valid)) != (155, 52):
        raise ValueError((len(train), len(valid)))
    with tempfile.TemporaryDirectory() as d, gym.make("Walker2d-v5") as env:
        with patch.object(tune, "HERE", HERE):
            run = tune.build(d, env)

        def evaluate(rows, pts):
            with patch.object(tune, "panel", return_value=rows):
                return run("all", 0, pts)

        yield from search(train, valid, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--trace", type=Path, required=True)
    args = p.parse_args()
    with args.trace.open("w") as f:
        for row in rebuild(args.directory):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
    print(json.dumps(export(row["center"]), indent=2))
