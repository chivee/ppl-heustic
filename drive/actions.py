"""Fixed feedback alternatives for the same phase tracker."""

import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

from stride.tracker import EXPAND, GAINS


class Target:
    def __init__(self, v):
        self.plant = Walker2d()
        self.speed = v[0]
        self.lead = v[1] * 0.008 / GAINS
        self.bias = v[2:7][EXPAND]
        self.scale = 1 + v[7:11][[0, 1, 2, 3, 1, 2, 3]]

    def __call__(self, o, t):
        y = o.copy()
        y[:, 8] -= self.speed
        y[:, :8] += self.lead * y[:, 9:] + self.bias
        y[:, 10:] *= self.scale
        return self.plant(y, t)


class Feedback:
    def __init__(self, cycle, setting):
        self.cycle = cycle
        cycle.plant = Target(np.asarray(setting))
        self.gain = float(setting[-1])

    @property
    def error(self):
        return self.cycle.error

    def track(self, x, step, mass, last):
        return self.cycle.track(x, step, self.gain, last)
