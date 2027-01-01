"""Offline local search starting from the previous feedback settings."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from direct.development import tune

ROOT = Path(__file__).parent
RUNS = {"delay": 827, "mixed": 928, "heavy": 1331}


def start(name):
    if name == "heavy":
        name = "mixed"
    data = json.loads((ROOT.parents[1] / "direct/development/centers.json").read_text())
    x = np.round(data[name][tune.JOBS[name][2]], 5)
    x[1:6] = np.round(x[1:6] + x[0], 5)
    x[0] = 0.0
    return x if name == "delay" else np.r_[x, 0.0, 0.0, 0.0]


def refine(name, evaluate, count):
    seed = RUNS[name]
    rng = np.random.default_rng(seed)
    mean = start(name)
    scales = tune.SCALES * 0.43
    if name != "delay":
        scales = np.r_[scales, 0.42, 0.18, 0.45]
    n = len(scales)
    # Rank within the same four or five worlds. Use a lower-tail term to
    # penalize early falls that a large return on one seed would conceal.
    for k in range(count):
        yield mean
        noise = rng.normal(size=(6, n))
        samples = np.vstack((noise, -noise))
        candidates = mean + scales * samples
        results = evaluate(name, seed * 1000 + k, candidates)
        ret, steps = results[..., 0], results[..., 1]
        utility = ret + 0.6 * np.minimum(steps, 990)
        value = 0.5 * utility.mean(1) + 0.5 * np.sort(utility, axis=1)[:, :2].mean(1)
        rank = np.argsort(value)
        mean = mean + 0.65 * scales * (samples[rank[-4:]].mean(0) - samples[rank[:4]].mean(0)) / 2
        scales *= 0.992


if __name__ == "__main__":
    import gymnasium as gym

    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUNS)
    parser.add_argument("--rounds", type=int, default=48)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp, gym.make("Walker2d-v5") as env:
        if args.name != "delay":
            # Use the same ABI, world-reset code and original gait as direct.
            original = tune.panel

            def panel(env, job, seed):
                data = original(env, "mixed", seed)
                if job == "mixed":
                    return data
                rng = np.random.default_rng(seed)
                return [
                    np.r_[rng.uniform(0.68, 1.32), rng.uniform(1.08, 1.18), row[2:]] for row in data
                ]

            tune.HERE = ROOT
            tune.panel = panel
        evaluate = tune.build(temp, env)
        for row in refine(args.name, evaluate, args.rounds):
            print(json.dumps(row.tolist()), flush=True)
