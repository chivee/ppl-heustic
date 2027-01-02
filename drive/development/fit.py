"""Fit a recent measurement on Cadence A. Estimate prediction noise on Cadence B."""

import json
import sys
from pathlib import Path

import numpy as np

from drive.mass import WIDTH, features, measurement, posterior


def train(folder):
    z = np.load(folder / "data.npz")
    s = z["snap"]
    mass = s[:, 1]
    first = s[:, 20] < 4125
    x = np.array(
        [features(w, h[-WIDTH:, 17:23]) for w, h in zip(z["window"], z["hist"], strict=True)]
    )
    center = x[first].mean(0)
    scale = x[first].std(0) + 1e-8
    offset = mass[first].mean()
    f = (x[first] - center) / scale
    beta = np.linalg.solve(f.T @ f + np.eye(f.shape[1]) * 4, f.T @ (mass[first] - offset))
    model = {"center": center.tolist(), "offset": float(offset), "slope": (beta / scale).tolist()}
    y = np.array([measurement(row, model) for row in x])
    for name, pred in [("sigma", y), ("short", s[:, 33]), ("hybrid", s[:, 36])]:
        err = pred[~first] - mass[~first]
        model[name] = float(np.sqrt(np.mean(err**2)))
        post = np.array([posterior(x, model[name]) for x in pred])
        print(
            name,
            model[name],
            np.mean(abs(post[~first, 0] - mass[~first])),
            np.mean((post[~first, 1] - (mass[~first] < 0.96)) ** 2),
        )
        for cut in (0.65, 0.8, 0.9, 0.95, 0.99):
            light = mass < 0.96
            take = post[:, 1] > cut
            print(
                cut,
                [
                    (int((~take & light & sel).sum()), int((take & ~light & sel).sum()))
                    for sel in [first, ~first]
                ],
            )
    return model


if __name__ == "__main__":
    model = train(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
