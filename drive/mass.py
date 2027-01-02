"""A likelihood for the current mass from the recent response to our own commands."""

import numpy as np

WIDTH = 80
# Equal prior probability on a sizeable unloading and the original machine.
# Marginalize the size of a drop rather than fixing it at one reference mass.
GRID = np.r_[np.arange(80, 95) / 100.0, 1.0]
PRIOR = np.r_[np.full(15, 0.5 / 15), 0.5]


def features(window, actions):
    x = window[-WIDTH:, :18]
    v = x[:, 8:17]
    dv = np.diff(v, axis=0)
    work = actions[:-1] * dv[:, 3:]
    return np.concatenate(
        [stat(block, axis=0) for block in (x, actions, work, dv) for stat in (np.mean, np.std)]
    )


def measurement(f, model):
    return float(model["offset"] + (f - model["center"]) @ model["slope"])


def posterior(z, sigma):
    energy = ((z - GRID) / sigma) ** 2 / 2
    w = PRIOR * np.exp(energy.min() - energy)
    w /= w.sum()
    return float(w @ GRID), float(w[:-1].sum())
