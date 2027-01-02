"""Development only: paired derivative-free search over static feedback gains."""

import json
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np

from direct.development import tune
from inertia.development.export import ROOT, SELECTED

HERE = Path(__file__).resolve().parent
SEEDS = {"delay": 1531, "mixed": 1532}


def initial(job):
    name, index, _ = SELECTED[list(SEEDS).index(job)]
    p = np.array(json.loads((ROOT / f"{name}.jsonl").read_text().splitlines()[index]))
    p[1:6] += p[0]
    p[0] = 0
    return p.round(5) if job == "delay" else np.r_[p.round(5), np.zeros(6)]


def evolve(evaluate, name, n):
    rng = np.random.default_rng(SEEDS[name])
    center = initial(name)
    scales = tune.SCALES.copy()
    if name != "delay":
        scales = np.r_[scales, 0.32, 0.18, 0.38, 0.023, 0.023, 0.016, 0.016, 0.24, 0.24]
    scales[13] *= 2
    scales *= 0.37
    path = np.zeros_like(center)
    for i in range(n):
        # Include incumbent, favor consistency over occasional fast strides.
        perturb = rng.normal(size=(6, len(center)))
        directions = np.vstack([np.zeros_like(center), perturb, -perturb])
        step = scales * max(0.4, 0.992**i)
        values = center + step * directions
        scores = evaluate(name, SEEDS[name] * 1000 + i, values)
        ret = scores[:, :, 0]
        utility = ret + 1.2 * np.minimum(scores[:, :, 1], 995) - 500 * (scores[:, :, 1] < 990)
        quality = 0.50 * utility.mean(1) + 0.50 * utility.min(1)
        yield {
            "center": center.tolist(),
            "mean": ret.mean(),
            "best": ret[quality.argmax()].mean(),
            "full": int(np.sum(scores[:, :, 1] == 1000)),
        }
        order = np.argsort(quality)
        move = (directions[order[-4:]].mean(0) - directions[order[:4]].mean(0)) / 2
        path = 0.75 * path + 0.25 * move
        center += step * (0.7 * move + 0.6 * path)


if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2])
    with tempfile.TemporaryDirectory() as d, gym.make("Walker2d-v5") as env:
        if name != "delay":
            tune.HERE = HERE
            base_panel = tune.panel

            def panel(env, job, seed):
                return base_panel(env, "mixed", seed)[:4]

            tune.panel = panel
        evaluate = tune.build(d, env)
        for row in evolve(evaluate, name, n):
            print(json.dumps(row), flush=True)
