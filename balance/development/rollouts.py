"""Create matched development states immediately before the proposed interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from balance.development.cache import corpus, videos
from balance.development.density import extract, public
from rescue.development.snapshots import replay


def alert(r, s):
    t = np.arange(len(r))
    legs = r[:, [11, 14]].min(1) < -1.78
    suspect = (s > 8) & legs & ((r[:, 8] < 0.0005) | (r[:, 2] < 1.05))
    ids = np.flatnonzero(((s > 17) | suspect) & (t <= 980))
    if len(ids):
        return ids[0]


def jobs(path):
    with np.load(path / "alerts.npz") as scores:
        for i, ((c, _), r, s) in enumerate(
            zip(corpus(), videos(path), scores.values(), strict=True)
        ):
            if len(r) != len(s):
                raise ValueError("time alignment")
            t = alert(r, s)
            if t is not None:
                f = extract(public(r[max(t - 4, 0) : t + 1]))[-1]
                yield (i, c, r, t), np.r_[i, t, len(r), len(r) - t, s[t], f]


def cue(r, s):
    # The deployment gate is slightly wider, and also requires latency evidence.
    q = r[:, 10:16]
    k = q[:, 0] + q[:, 1] > q[:, 3] + q[:, 4]
    a = np.where(k, q[:, 5], q[:, 2])
    knee = np.where(k, q[:, 4], q[:, 1])
    t = np.arange(len(r))
    hit = (
        (s > 8)
        & (r[:, 2] < 1.09)
        & (r[:, 2] > 1.01)
        & (knee < -1.98)
        & (a > 0.72)
        & (r[:, 8] < 0.00046)
        & (r[:, 4] > 5)
        & (r[:, 3] < 0.25)
        & (t >= 160)
        & (t <= 900)
    )
    return np.argmax(hit)


def early(path):
    with np.load(path / "early.npz") as scores:
        for i, ((c, _), r, s) in enumerate(
            zip(corpus(), videos(path), scores.values(), strict=True)
        ):
            t = cue(r, s)
            if t:
                yield i, c, r, t


def prepare(path):
    tasks, x = zip(*jobs(path))
    np.save(path / "x9.npy", np.vstack(x))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay, tasks))
        following = list(pool.map(replay, early(path)))
    np.savez(path / "s9.npz", *rows)
    np.savez(path / "onset.npz", *following)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    prepare(p.parse_args().directory)
