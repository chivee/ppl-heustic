"""Screen fixed feedback settings offline using archived Walker2d states."""

import sys
from pathlib import Path

import numpy as np

from stride.development.search import build, coefficients

ROOT = Path(__file__).resolve().parents[2]
# speed, look-ahead adjustment, height bias, lean, hip/knee/ankle biases,
# spinal and joint velocity gain adjustments, fixed load
INITIAL = np.array([1.3, -0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
SCALE = np.array([0.53, 0.255, 0.009, 0.014, 0.016, 0.015, 0.017, 0.064, 0.07, 0.064, 0.07, 0.075])
NAMES = ("light", "normal", "all", "high", "low")


def encode(action, mix, tail):
    x = mix.copy()
    x[23] -= action[0]
    x[9] += action[1]
    x[15:20] += action[2:7]
    x[11:15] *= 1 + action[7:11]
    x[[0, 8]] *= action[-1] ** x[6]
    x[[21, 22]] *= action[-1] ** x[20]
    x[[6, 20]] = 0
    return np.r_[x, tail]


def folders(q):
    return (q[:, 1] < 0.96, q[:, 1] > 0.96, np.ones(len(q), bool), q[:, 0] > 1.05, q[:, 0] < 0.95)


def optimize(q, evaluate, mix, tail, j, rounds=44):
    rng = np.random.default_rng(620 + j)
    pool = q[folders(q)[j]]
    size = len(INITIAL)
    center = np.zeros(size)
    cov = np.eye(size)
    trace = np.zeros(size)
    for k in range(rounds):
        delta = rng.multivariate_normal(np.zeros(size), cov, size=12)
        delta[0] = 0
        step = 0.82 - 0.60 * k / rounds
        values = INITIAL + SCALE * (center + delta * step)
        values[:, -1] = np.clip(values[:, -1], 0.75, 1.3)
        cases = pool[rng.choice(len(pool), size=8, replace=False)]
        scores = evaluate(cases, np.array([encode(v, mix, tail) for v in values]))
        score = scores[:, :, 0] + 3 * (scores[:, :, 1] - 310)
        obj = 0.6 * score.mean(1) + 0.4 * np.sort(score, axis=1)[:, :2].mean(1)
        elite = delta[np.argsort(-obj)[:4]]
        move = elite.mean(0)
        trace = 0.7 * trace + 0.65 * move
        cov = 0.935 * cov + 0.04 * elite.T @ elite / 4 + 0.025 * np.outer(trace, trace)
        center += 0.78 * step * move
        yield values[0]


def run(folder):
    data = np.load(folder / "data.npz")["snap"]
    # The first blinded Cadence panel is now development data.
    q = data[data[:, 20] < 4125]
    with np.load(ROOT / "stride/cycle.npz") as z:
        tail = coefficients(z)
        mix = z["mix"]
    evaluate = build()
    for j, name in enumerate(NAMES):
        x = []
        for v in optimize(q, evaluate, mix, tail, j):
            x.append(v)
            if len(x) % 11 == 0:
                print(name, len(x), flush=True)
        np.save(folder / f"{name}.npy", np.array(x))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
