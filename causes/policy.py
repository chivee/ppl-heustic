"""Walker feedback from public pose, motor response and contact evidence."""

import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

from causes.observer import Ground, Load, Tilt
from causes.settings import DELAY, MIXED
from direct.policy import DT
from inertia.policy import Adaptive
from inertia.settings import HEAVY, LIGHT


class Walker(Adaptive):
    allow_fast = True

    def _begin(self, o):
        super()._begin(o)
        self.tilt, self.grip = Tilt(), Ground()
        self.mass = Load()
        self.pitch_offset = 0.0
        self.load = 1.0
        self.initial_unit = False
        self.quiet = True
        self.relax = False

    def _response(self, o, step):
        self.grip.observe(o, step)
        if step and self.noisy:
            self.tilt.observe(self.prev, o, step, self.noise)
            self.pitch_offset = self.tilt.bias
            self.mass.pitch = self.prev[1] - self.pitch_offset
            self.mass.dirty = self.tilt.change > 0.5
            self.mass.fast = self.allow_fast and self.initial_unit and self.quiet
        super()._response(o, step)
        if abs(self.pitch_offset) > 0.045:
            self.pitch_offset *= 0.85
        if step:
            if step == 80:
                self.initial_unit = self.mass.n >= 3 and abs(self.load - 1.0) < 0.035
            self.quiet &= self.noise < 0.00009 and abs(self.pitch_offset) < 0.02
            # A convincing reduction in load with no sign of sensor failure:
            # keep the faster, unmodified nominal gait instead of scaling down.
            self.relax = (
                self.initial_unit
                and self.quiet
                and step > 110
                and self.load < 0.945
                and self.mass.mean < 0.95
                and self.mass.sd < 0.025
            )

    def compensate(self):
        super().compensate()
        # Require agreement across multiple readings before retuning the gait.
        m = self.mass.mean
        if self.mass.n >= 3 and abs(m - 1.0) > max(0.032, 1.6 * self.mass.sd):
            self.load += 0.25 * (m - self.load)
        elif self.mass.sd < 0.018 and abs(m - 1.0) < 0.022:
            self.load += 0.3 * (1.0 - self.load)
        self.scale = self.load**0.82 if abs(self.load - 1.0) > 0.018 else 1.0

    def choose(self, t):
        if self.scale > 1.055:
            return HEAVY
        if not self.noisy:
            return DELAY
        if self.light(t):
            return LIGHT
        return MIXED

    def _act_one(self, obs, step):
        o = np.asarray(obs, dtype=np.float64)
        x = self._sense(o, step)
        if self.active and self.relax:
            x = o.copy()
            if self.noisy and abs(self.grip.running - 1.0) > 0.04:
                x[8] += 0.6 * (self.grip.running - 1.0)
        elif self.active:
            lead, gain, bias, output, history = self.choose(step)
            x[:8] += DT * lead * o[9:]
            x[9:] *= gain
            x[:9] += bias
            x[1] -= self.pitch_offset
            if self.scale < 0.975:
                x[8] += 0.25 * (self.grip.high - self.grip.low)
            elif self.initial_unit and self.quiet and self.noisy:
                x[8] += 0.6 * (self.grip.running - 1.0)
        u = Walker2d.__call__(self, x[None], step)[0]
        if self.active and not self.relax:
            u = np.clip(self.scale * (output * u + history * self.command), -1.0, 1.0)
        self.prior, self.command = self.command, u.copy()
        return u
