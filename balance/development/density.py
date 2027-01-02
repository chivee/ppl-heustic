"""Class-conditional multivariate t mixtures for approaching termination."""

import argparse
from pathlib import Path

import numpy as np

from balance.development.cache import fit_mask, videos


def public(r):
    return np.c_[r[:, 2:7], r[:, 10:16], r[:, 24:30], r[:, 7], r[:, 8]]


def feat(y):
    # public height, pitch, vx vz spin, angles, rates, mass,noise
    j = np.maximum(np.arange(len(y)) - 3, 0)
    a = y[:, :17].copy()
    b = np.c_[a[:, :11] - a[j, :11], y[:, 17], np.sqrt(y[:, 18])]
    x = np.c_[a, b]
    return x


def swap(x):
    x = x.copy()
    for i in (5, 11, 22):
        x[:, i : i + 6] = np.roll(x[:, i : i + 6], 3, axis=1)
    return x


def extract(y):
    x = feat(y)
    v = x[:, 5] + x[:, 6] - (x[:, 8] + x[:, 9])
    return np.where((v > 0)[:, None], swap(x), x)


def crop(r):
    return np.where((r[:, 9] > 0) & (np.arange(len(r)) >= 60))[0]


def data(records, lo=8, hi=36):
    a = []
    b = []
    for r in records:
        x = extract(public(r))
        t = crop(r)
        a.append(x[t[t < len(r) - 60][::7]])
        if len(r) < 1000 and len(t) > 0:
            b.append(x[t[(len(r) - t >= lo) & (len(r) - t < hi)]])
    return np.vstack(a), np.vstack(b)


def mix(x, k, rng, reg):
    sigma = np.std(x, 0)
    m = x.mean(0)
    n = min(len(x), 16000)
    y = ((x - m) / sigma)[rng.choice(len(x), n, replace=False)]
    u = y[rng.choice(n, k, replace=False)]
    for i in range(18):
        z = (2 * y @ u.T - (u * u).sum(1)).argmax(1)
        u = np.array(
            [y[z == j].mean(0) if (z == j).any() else y[rng.integers(n)] for j in range(k)]
        )
    u = u * sigma + m
    z = (2 * ((x - m) / sigma) @ ((u - m) / sigma).T - (((u - m) / sigma) ** 2).sum(1)).argmax(1)
    out = []
    for j in range(k):
        a = x[z == j]
        if len(a) < 5:
            continue
        mean = a.mean(0)
        cov = np.cov(a, rowvar=False) + reg * np.diag(sigma**2)
        out.append((mean, np.linalg.inv(cov), np.linalg.slogdet(cov)[1], np.log(len(a) / len(x))))
    return out


def train(records, ng=42, nb=18, reg=0.052, lo=9, hi=40):
    rng = np.random.default_rng(5219)
    g, b = data(records, lo, hi)
    print("data", g.shape, b.shape, flush=True)
    a = mix(g, ng, rng, reg)
    c = mix(b, nb, rng, reg)
    mean, precision, ld, weight = map(np.stack, zip(*(a + c)))
    return {"mean": mean, "precision": precision, "ld": ld, "weight": weight, "cut": len(a)}


def ll(x, model, df=32):
    m, p, ld, w, cut = [model[k] for k in ("mean", "precision", "ld", "weight", "cut")]
    a = np.column_stack([(((x - mu) @ pr) * (x - mu)).sum(1) for mu, pr in zip(m, p)])
    v = -0.5 * (x.shape[1] + df) * np.log1p(a / df) - 0.5 * ld + w
    return np.logaddexp.reduce(v[:, cut:], axis=1) - np.logaddexp.reduce(v[:, :cut], axis=1)


def test(records, model, df):
    out = []
    for r in records:
        y = ll(extract(public(r)), model, df)
        y[:60] = -99
        y[r[:, 9] == 0] = -99
        out.append(y)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    records = list(videos(path))
    if len(records) != 2158:
        raise ValueError("missing development data")
    model = train([r for i, r in enumerate(records) if fit_mask(i)])
    np.savez(path / "det.npz", **model)
    np.savez(path / "alerts.npz", *test(records, model, 32))

    ahead = train([r for i, r in enumerate(records) if fit_mask(i)], nb=16, reg=0.04, lo=48, hi=67)
    np.savez(path / "anticipate.npz", **ahead)
    np.savez(path / "early.npz", *test(records, ahead, 32))
