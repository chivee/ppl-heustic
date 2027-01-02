"""Causal consistency checks before trusting a change of controller."""

import math

import numpy as np


class History:
    def __init__(self):
        self.noise = []
        self.height = []
        self.rise = 0.0
        self.vertical = None
        self.light = 0.0
        self.count = 0

    def observe(self, o, mass, variance):
        self.count += 1
        # Grid points 0.76 through 0.93. Treat this as persistence, not
        # independent evidence from repeated copies of a posterior.
        self.light += float(mass.weight[:18].sum())
        if len(self.height) < 210:
            if self.vertical is not None:
                self.rise += 0.004 * (self.vertical + o[9])
            self.vertical = o[9]
            self.height.append(o[0] - 1.25 - self.rise)
            self.noise.append(math.sqrt(variance))

    @property
    def persistent(self):
        return self.light / self.count

    def stability(self):
        # Profile log likelihood gain of separate variance per block over
        # one common variance. Temper it for the smoothed, correlated readings.
        var = np.square(np.mean(np.reshape(self.noise, (10, 21)), axis=1)) + 1.5e-6
        change = 2.5 * (10 * np.log(var.mean()) - np.log(var).sum())
        shift = abs(np.mean(np.reshape(self.height, (21, 10)), axis=1)).max()
        return float(change), float(shift)


def context(t, k, f, noisy, late, persistent):
    """Partition proposed corrections by *physical* support for a fall."""
    z, p, v, vz, spin = f[:5]
    # Ballistic drop if neither foot restores support in the next 100 ms.
    floor = z + 0.10 * vz - 0.04905
    # An upward speed cannot undo height already lost at this frame.
    if k >= 14:
        if noisy and late >= 2 and t >= 400 and v < 7 and abs(spin) > 1:
            return "fold"
        return "uncertain_timing"
    if not noisy:
        return "drop" if min(z, floor) < 0.84 and z < 0.93 and v < 3.5 else "timing"
    if persistent > 0.65:
        if floor < 0.90 or (z > 1.1 and abs(p) > 0.30):
            return "light"
        return "other_light"
    return "ambiguous"
