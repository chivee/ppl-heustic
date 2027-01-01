"""A development candidate for rapid adaptation after the starting gait."""

import numpy as np

from estimator.controls import Rolling
from inertia.policy import Adaptive
from inertia.posterior import BASE, SCALES, Mass


class QuickMass(Mass):
    def observe(self, t, x, y, z, std):
        if t < 25 or std >= 0.015:
            return super().observe(t, x, y, z, std)
        if abs(x) < 0.12:
            return
        # Retain a wider range of possible jumps, then use full-strength
        # evidence from high-precision observations after the starting gait.
        keep = 0.997 ** (t - self.last)
        self.weight = keep * self.weight + (1.0 - keep) * BASE
        self.last = t
        width = 0.7 * std

        def density(impulse):
            return np.exp(-0.5 * ((x - impulse / SCALES) / width) ** 2)

        self.weight *= 0.8 * density(y) + 0.2 * density(z) + 0.05 * width
        self.weight /= self.weight.sum()
        self.mean = self.weight @ SCALES
        self.sd = float(np.sqrt(self.weight @ (SCALES - self.mean) ** 2))
        self.n += 1


class Quick(Adaptive):
    def _begin(self, o):
        super()._begin(o)
        self.mass = QuickMass()


class Observers(Mass):
    def __init__(self):
        super().__init__()
        self.median = Rolling(5)
        self.quick = QuickMass()

    def observe(self, t, x, y, z, std):
        super().observe(t, x, y, z, std)
        self.median.observe(t, x, y, z, std)
        self.quick.observe(t, x, y, z, std)


class Reference(Adaptive):
    def _begin(self, o):
        super()._begin(o)
        self.mass = Observers()

    def compensate(self):
        pass
