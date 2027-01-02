"""Predict loss of balance with a finite mixture and apply short recovery commands."""

from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MIRROR = np.arange(30)
for j in (5, 11, 22):
    MIRROR[j : j + 6] = np.roll(MIRROR[j : j + 6], 3)


class Likelihood:
    def __init__(self, filename):
        with np.load(ROOT / filename) as z:
            self.mean = z["mean"]
            self.precision = z["precision"]
            self.base = z["weight"] - 0.5 * z["ld"]
            self.cut = int(z["cut"])

    def __call__(self, x):
        diff = x - self.mean
        q = np.einsum("ri,rij,rj->r", diff, self.precision, diff)
        ll = self.base - 31.0 * np.log1p(q / 32.0)
        return float(np.logaddexp.reduce(ll[self.cut :]) - np.logaddexp.reduce(ll[: self.cut]))


NEAR = Likelihood("det.npz")


def feature(q, o):
    x = np.empty(17)
    x[:2] = q.position[:2]
    x[1] -= q.pitch_offset
    x[2:5] = o[8:11]
    x[5:11] = q.position[2:]
    x[11:] = o[11:]
    return x


def inputs(y, prev, mass, noise):
    f = np.empty(30)
    f[:17] = y
    f[17:28] = y[:11] - prev[:11]
    f[28] = mass
    f[29] = np.sqrt(noise)
    mirror = y[5] + y[6] > y[8] + y[9]
    return (f[MIRROR] if mirror else f), bool(mirror)


def command(x, i, flip, base):
    if i < x[0]:
        phase = 0
    elif i < x[0] + x[1]:
        phase = 1
    elif i < x[0] + x[1] + x[2]:
        phase = 2
    else:
        return base
    bias = x[6 + 6 * phase : 12 + 6 * phase]
    if flip:
        bias = np.roll(bias, 3)
    return np.clip(base * (1 - x[phase + 3]) + bias, -1.0, 1.0)


EARLY = Likelihood("anticipate.npz")
with np.load(ROOT / "controls.npz") as controls:
    PROGRAM = controls["p"]
    CENTERS = controls["u"]
    SCALES = controls["s"]


class Guard:
    def __init__(self):
        self.window = deque(maxlen=3)
        self.events = []
        self.flip = False
        self.declined = False

    def trigger(self, t, f, agent, proactive=True):
        z, p, v, _vz, spin, _hip, knee, ankle = f[:8]
        if (
            proactive
            and 160 <= t <= 900
            and agent.mass.late > 0
            and 1.01 < z < 1.095
            and knee < -1.98
            and ankle > 0.72
            and agent.noise < 0.00046
            and v > 5
            and p < 0.25
        ):
            score = EARLY(f)
            if score > 7:
                return (14 if spin < 0 else 15), score
        score = NEAR(f)
        if score <= 8:
            return None
        if score <= 17 and (min(knee, f[9]) >= -1.78 or (agent.noise >= 0.0005 and z >= 1.05)):
            return None
        k = int(np.square(f[:17] / SCALES - CENTERS).sum(1).argmin())
        if score <= 17 and k not in {1, 3, 6}:
            # The offline maneuvers were optimized at first passage. Do
            # not retry the same test deeper into this excursion.
            self.declined = True
            return None
        return k, score

    def protect(self, agent, o, t, base):
        y = feature(agent, o)
        if 60 <= t <= 980 and agent.active and not self.events and not self.declined:
            f, flip = inputs(y, self.window[0], agent.mass.mean, agent.noise)
            cue = self.trigger(t, f, agent, agent.predict_early)
            if cue is not None:
                self.events.append((t, *cue))
                self.flip = flip
        self.window.append(y)
        if self.events:
            start, k, _ = self.events[-1]
            return command(PROGRAM[k], t - start, self.flip, base)
        return base
