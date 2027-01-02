"""A shared probability of a sensor offset in torso height and pitch."""

from math import exp

import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

from carry.policy import Smooth


class Joint(Smooth):
    correct = True
    power = 0.16

    def _begin(self, o):
        super()._begin(o)
        self.follow = False
        self.predicted = o[:2].copy()
        self.offset = np.zeros(2)
        self.spread = 0.00001
        self.probability = 0.0
        self.calm_start = True
        self.uses = 0

    def _response(self, o, step):
        super()._response(o, step)
        if not step:
            return
        # Integrate vertical and angular velocity. Compare to the two
        # position sensors. Saturated angular speed invalidates that residual.
        noise = max(0.000002, min(0.00015, float(self.spread)))
        pred = self.predicted + 0.004 * (o[9:11] + self.prev[9:11])
        residual = o[:2] - pred
        clipped = max(abs(o[10]), abs(self.prev[10])) > 9.6
        if clipped:
            residual[1] = self.offset[1]
        # Approximate odds for Gaussian innovations versus broad contamination.
        # The prior and density normalization are absorbed into one constant.
        energy = min(80.0, sum(residual * residual) / (noise * 1.8 + 1.0e-5))
        self.probability = 1.0 / (1.0 + 300.0 * exp(-0.5 * energy))
        self.offset = 0.3 * self.offset + 0.7 * (self.probability * residual)
        self.predicted = pred + 0.15 * (residual - self.offset)
        if clipped:
            self.predicted[1] = o[1] - self.offset[1]
        if step < 80:
            self.calm_start &= self.quiet
        if step == 80:
            self.follow = (
                self.noisy and self.calm_start and self.initial_unit and self.mass.sd < 0.04
            )
        if not self.noisy or self.noise > 0.00025 or self.load > 1.04:
            self.follow = False
        if step < 80 or self.probability < 0.2:
            self.spread = 0.93 * self.spread + 0.07 * self.noise

    def _act_one(self, obs, step):
        action = super()._act_one(obs, step)
        if not self.follow:
            return action
        x = obs.copy()
        self.uses += 1
        if self.correct:
            x[:2] -= self.offset
        u = Walker2d.__call__(self, x[None], step)[0]
        self.command = u * min(1.0, max(0.8, self.load)) ** self.power
        return self.command.copy()


class NoCorrection(Joint):
    """Same regime selection and mass compensation without offset subtraction."""

    correct = False
