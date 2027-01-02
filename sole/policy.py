"""Choose one of two control adjustments from a posterior over contact conditions."""

import numpy as np

from sole.model import WIDTH, features, load, posterior
from stride.policy import Stride
from stride.tracker import GAINS

DECIDE = 405
MODEL = load()


class Adjustment:
    def __init__(self, plant, shorter):
        self.plant = plant
        self.shorter = shorter

    def __call__(self, o, step):
        y = o.copy()
        if self.shorter:
            # Remove 0.42 frames of look-ahead from the Walker2d branch.
            y[:, :8] -= 0.42 * 0.008 * y[:, 9:] / GAINS
        else:
            # Increase the effective speed target by 0.45 m/s.
            y[:, 8] -= 0.45
        return self.plant(y, step)


class Sole(Stride):
    mode = "adaptive"

    def _begin(self, o):
        super()._begin(o)
        self.window = np.zeros((WIDTH, 19))
        self.probe = None
        self.choice = "stay"

    def _act_one(self, o, t):
        u = super()._act_one(o, t)
        if DECIDE - WIDTH < t <= DECIDE:
            row = self.window[t - DECIDE + WIDTH - 1]
            row[:8] = self.position
            row[1] -= self.pitch_offset
            row[8:17] = o[8:]
            row[17:] = self.mass.mean, self.noise
        if t == DECIDE:
            f = features(self.window)
            mu, w = posterior(f, MODEL)
            v = self.mass.pdf
            self.probe = {
                "grip": mu,
                "belief": w.tolist(),
                "noise": float(f[3]),
                "short": float(self.mass.mean),
                "posterior": float(v.mean),
                "sd": float(v.sd),
                "pitch": float(self.tilt.bias),
                "initial": float(self.pitch_offset),
            }
            if self.noisy and f[3] < 0.012 and self.trip >= 300 and self.mode != "stay":
                self.choice = self.mode
                if self.mode == "adaptive":
                    self.choice = "shorter" if w[2] > 0.60 else "faster"
                self.engine.plant = Adjustment(self.engine.plant, self.choice == "shorter")
        return u
