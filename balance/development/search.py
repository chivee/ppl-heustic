"""Mirror pairs of limbs, cluster alarms, search three-phase command programs."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from balance.development.cache import fit_mask
from inertia.settings import DELAY, HEAVY, LIGHT, NOISY
from stride.development import search as core

ROOT = Path(__file__).resolve().parent


def km(x, k=10):
    scale = np.r_[0.11, 0.32, 2.5, 1.6, 9.0, 0.62, 0.75, 1.0, 0.62, 0.75, 1.0, np.ones(6) * 17.0]
    y = x[:, 5:22] / scale
    rng = np.random.default_rng(14)
    u = y[rng.choice(len(y), k, replace=False)]
    for t in range(50):
        j = np.argmax(2 * y @ u.T - np.square(u).sum(1), 1)
        u = np.stack([y[j == v].mean(0) for v in range(k)])
    return j, u, scale


def load_data(path):
    X = np.load(path / "x9.npy")
    snaps = list(np.load(path / "s9.npz").values())
    rows = []
    for x, r in zip(X, snaps, strict=True):
        if not np.array_equal(r[[20, 22]], x[:2]):
            raise ValueError("state mismatch")
        rows.append(setup(r))
    return X, rows


def setup(r):
    s = r[36] ** 0.82 if abs(r[36] - 1.0) > 0.02 else 1.0
    m = HEAVY if s > 1.055 else DELAY if r[37] == 0.0 else LIGHT if s < 0.971 else NOISY
    flip = int(r[39] + r[40] > r[42] + r[43]) * 3
    conf = np.concatenate(m)
    return np.r_[s, flip, conf, r]


def optimize(ev, h, n, seed):
    rng = np.random.default_rng(seed)
    mu = np.zeros(24)
    mu[:3] = [4, 5, 6]
    mu[3:6] = 0.28
    sig = np.r_[[1.5, 2.0, 2.5], [0.38] * 3, [0.78] * 18]
    cov = np.eye(24)
    best = []
    for i in range(n):
        z = rng.multivariate_normal(np.zeros(24), cov, 14)
        z[0] = 0
        step = 0.94 - 0.58 * i / n
        p = mu + sig * step * z
        p[:, :3] = p[:, :3].round().clip(0, 15)
        p[:, 3:6] = p[:, 3:6].clip(-0.75, 1.4)
        batch = [h[j] for j in rng.choice(len(h), min(9, len(h)), replace=False)]
        out = ev(batch, p)
        quality = (out[:, :, 1] + 0.045 * out[:, :, 0]).mean(1)
        elite = z[np.argsort(-quality)[:4]]
        cov = 0.932 * cov + 0.068 * elite.T @ elite / 4
        mu += 0.81 * sig * step * elite.mean(0)
        if i % 8 == 0 or i == n - 1:
            best.append(p[0])
    return np.array(best)


def run(path, rerun):
    with patch.object(core, "ROOT", ROOT):
        rollout = core.build()

    def ev(tasks, params, horizon=100):
        if any(len(x) < 98 + 18 * min(horizon, 1000 - int(x[61])) for x in tasks):
            raise ValueError("incomplete disturbance tape")
        return rollout(tasks, np.c_[params, np.full(len(params), horizon)])

    X, rows = load_data(path)
    group, u, sc = km(X, 14)
    centers = []
    pulses = []
    stats = []
    saved = None if rerun else np.load(ROOT / "centers.npy")
    for k in range(14):
        g = [a for j, a in zip(group, rows, strict=True) if j == k]
        mask = np.array([fit_mask(a[59]) for a in g])
        train = [a for a, m in zip(g, mask) if m]
        p = np.vstack([np.zeros(24), optimize(ev, train, 65, 741 + k)]) if rerun else saved[k]
        centers.append(p)
        y = ev(g, p)
        score = y[:, :, 1] + 0.045 * y[:, :, 0]
        j = int(score[:, mask].mean(1).argmax())
        stats.append(np.stack([score[:, mask].mean(1), score[:, ~mask].mean(1)]))
        # Development choices after inspecting full closed-loop continuations.
        chosen = {1: 6, 6: 8, 11: 5}.get(k, j)
        pulses.append(p[chosen])
        print(k, len(train), len(g) - len(train), j, flush=True)
    np.save(path / "centers.npy", centers)
    np.save(path / "utility.npy", stats)
    with np.load(path / "onset.npz") as records:
        train = [setup(r) for r in records.values() if fit_mask(r[20])]
    early = (
        np.vstack([np.zeros(24), optimize(lambda g, p: ev(g, p, 180), train, 57, 329)])
        if rerun
        else np.load(ROOT / "early.npy")
    )
    np.save(path / "early.npy", early)
    return np.vstack([pulses, early[[7, 4]]]), u, sc


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("directory", type=Path)
    args.add_argument("--rerun", action="store_true")
    job = args.parse_args()
    p, u, s = run(job.directory, job.rerun)
    np.savez(job.directory / "controls.npz", p=p, u=u, s=s)
