"""Off-policy calibration from publicly archived pre-Stride episodes."""

import argparse
from pathlib import Path

import numpy as np

from causes.contest import disturbance
from rescue.development.density import frames
from rescue.development.streams import cases, training
from sole.model import WIDTH, features


def data(folder):
    for kind, fn in (("train", training), ("check", cases)):
        for j, ((c, _), r) in enumerate(zip(fn(), frames(folder, kind), strict=True)):
            if kind == "check" and (j < 10 or c.panel != "carry"):
                continue
            if kind == "train" and c.family != "traction" and j % 3:
                continue
            _, _, ph, sw = disturbance(c)
            for step in (405, 459, 579, 699, 819, 939):
                if step >= len(r):
                    break
                rows = r[step + 1 - WIDTH : step + 1]
                # Omit both simulator diagnostics in columns 0 and 1.
                y = np.c_[
                    rows[:, 2:4],
                    rows[:, 10:16],
                    rows[:, 4:7],
                    rows[:, 24:30],
                    rows[:, 7],
                    rows[:, 8],
                ]
                if y[:, 18].mean() ** 0.5 >= 0.012:
                    continue
                yield features(y), (sw or ph).get("friction_scale", 1.0)


def fit(x, mu):
    label = np.digitize(mu, [0.92, 1.08])
    center = x.mean(0)
    scale = x.std(0)
    z = (x - center) / scale
    coef = np.linalg.solve(z.T @ z + 25 * np.eye(z.shape[1]), z.T @ (mu - 1))
    score = z @ coef
    levels = np.array(
        [
            [score[label == c].mean(), score[label == c].std(), mu[label == c].mean()]
            for c in range(3)
        ]
    )
    return {"center": center, "scale": scale, "coef": coef, "levels": levels}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    x, mu = map(np.array, zip(*data(args.folder), strict=True))
    print(x.shape)
    np.savez(args.folder / "model.npz", **fit(x, mu))
