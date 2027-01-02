"""Offline estimation of two Student t models. No gradients or test observations."""

import argparse
import json
from pathlib import Path

import numpy as np


def frames(path, label):
    for f in sorted(path.glob(label + "-*.npz")):
        with np.load(f) as data:
            yield from data.values()


def examples(r, crossing):
    # Rows 0 and 1 are simulator diagnostics, excluded from all features.
    velocity = r[:, 4:7]
    posture = r[:, 10:16]
    z, p = r[:, 2:4].T
    step = np.arange(len(r))
    valid = (step > 80) & (r[:, 9] > 0)
    poses = []
    for a, b in ((0, 3), (3, 0)):
        h, k, ankle = posture[:, a : a + 3].T
        ho, ko, ao = posture[:, b : b + 3].T
        x = np.column_stack(
            (z, p, velocity, h, k, ho, ko, r[:, 24 + a], r[:, 25 + a], r[:, 25 + b])
        )
        hit = (
            valid
            & (ko >= crossing)
            & (np.roll(ko, 1) < crossing)
            & (ankle < -0.48)
            & (h < -0.45)
            & (ao > 0.28)
        )
        for t in np.flatnonzero(hit):
            poses.append((t, x[t]))
    # The label alone can look ahead within a development episode.
    folded = np.minimum(posture[:, 0] + posture[:, 1], posture[:, 3] + posture[:, 4])
    bad = np.flatnonzero((step > 70) & (folded < -3.4))
    event = bad[0] if len(bad) and len(r) < 1000 and len(r) - bad[0] < 100 else 10000
    for t, x in sorted(poses, key=lambda row: row[0]):
        yield x, 10 < event - t < 30, len(r) - t > 100


def model(x):
    cov = np.cov(x, rowvar=False)
    cov += 0.06 * np.diag(cov.diagonal())
    return {
        "count": len(x),
        "mean": x.mean(0).tolist(),
        "precision": np.linalg.inv(cov).tolist(),
        "logdet": np.linalg.slogdet(cov)[1],
    }


def fit(train, crossing):
    states = [row for seq in train for row in examples(seq, crossing)]
    x, bad, stable = map(np.array, zip(*states, strict=True))
    return {"crossing": crossing, "fold": model(x[bad]), "steady": model(x[~bad & stable])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--crossing", type=float, default=-1.5)
    args = parser.parse_args()
    print(json.dumps(fit(frames(args.directory, "train"), args.crossing), indent=2))
