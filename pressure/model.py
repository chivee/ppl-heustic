"""A second development experiment. Same public sensors as causes.Walker."""

from collections import deque
from math import exp

from causes.observer import contact
from causes.policy import Walker


class Impact:
    def __init__(self):
        self.window = deque(maxlen=170)
        self.low, self.high = 0.25, 0.25
        self.mean = 1.0
        self.ready = False

    def update(self, o, t):
        gap, _ = contact(o)
        self.window.append(gap)
        if t < 300 or t % 20:
            return
        near = sorted(h for h in self.window if h < 0.05)
        self.ready = len(near) >= 25
        if not self.ready:
            self.low, self.high = 0.25, 0.25
            self.mean = 1.0
            return
        depth = -near[int(0.05 * len(near))]
        duty = sum(g < -0.05 for g in near) / len(self.window)
        # Lower speed in early strides changes both observables.
        warm = max(0.0, (430 - t) / 130.0)
        depth_ref = 0.069 - 0.018 * warm
        duty_ref = 0.078 - 0.044 * warm
        score = 0.60 * (depth - depth_ref) / 0.012 + 0.40 * (duty - duty_ref) / 0.035
        score = min(3.0, max(-3.0, score))
        low, unit, high = [exp(-0.5 * ((score - x) / 0.62) ** 2) for x in (-1.0, 0.0, 1.0)]
        z = low + 2.0 * unit + high
        self.low, self.high = low / z, high / z
        self.mean = 1.0 + 0.235 * (self.high - self.low)


class Release(Walker):
    require_impact = True

    def _begin(self, o):
        super()._begin(o)
        self.impact = Impact()
        self.free = False
        self.applied = 0

    def _response(self, o, step):
        super()._response(o, step)
        self.impact.update(o, step)
        if not self.noisy or not self.active or not self.quiet or not self.initial_unit:
            self.free = False
            return
        certain = abs(self.load - 1.0) < 0.025 and self.mass.sd < 0.035
        # Only relax posture if dynamics are consistent with unchanged mass.
        pressure = max(self.impact.high, self.impact.low) > 0.55
        if (
            step >= 380
            and self.impact.ready
            and (pressure or not self.require_impact)
            and certain
            and abs(self.pitch_offset) < 0.012
        ):
            self.free = True
        if abs(self.load - 1.0) > 0.045 or abs(self.mass.mean - 1.0) > 0.055:
            self.free = False
        if self.free:
            self.relax = True
            self.applied += 1


class Always(Release):
    """Use identical reliability requirements but omit the friction test."""

    require_impact = False
