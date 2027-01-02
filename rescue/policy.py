"""Two sources of mass evidence and an event-driven recovery for Walker2d."""

import json
from math import exp, log, log1p
from pathlib import Path

import numpy as np

from causes.observer import Ground
from estimator.controls import Point, Rolling
from inertia.posterior import Mass

ROOT = Path(__file__).parent
DENSITY = json.loads((ROOT / "density.json").read_text())
PULSE = json.loads((ROOT / "pulse.json").read_text())
MODELS = [
    (np.array(d["mean"]), np.array(d["precision"]), d["logdet"])
    for d in (DENSITY["fold"], DENSITY["steady"])
]
PRIOR = log(DENSITY["fold"]["count"] / DENSITY["steady"]["count"])


def fold_probability(x):
    """Tempered Student likelihood ratio at one defined gait event."""
    ll = []
    for mean, precision, ld in MODELS:
        u = x - mean
        ll.append(-0.5 * (ld + 18.0 * log1p((u @ precision @ u) / 6.0)))
    odds = PRIOR + 0.4 * (ll[0] - ll[1])
    return 1.0 / (1.0 + exp(min(80.0, -odds)))


class Parallel(Rolling):
    """Both estimators see the impulses from the actually issued commands."""

    def __init__(self):
        super().__init__(5)
        self.pdf = Mass()

    def observe(self, t, x, y, z, std):
        super().observe(t, x, y, z, std)
        if std < 0.06 or t < 10:
            self.pdf.observe(t, x, y, z, std)


class Rescue(Point):
    use_mass = True
    use_pulse = True
    use_grip = True

    def __init__(self):
        super().__init__(5)

    def _begin(self, o):
        super()._begin(o)
        self.mass = Parallel()
        self.ground = Ground()
        self.uncertain = self.light_start = False
        self.blends = self.reductions = self.grip_adjustments = 0
        self.peak = 0.0
        self.start_pulse = -1
        self.rear = 0
        self.previous_pose = np.zeros(6)

    def _response(self, o, step):
        self.t = step
        if step <= 104:
            self.ground.observe(o, step)
        super()._response(o, step)

    def compensate(self):
        super().compensate()
        if not self.use_mass:
            return
        v = self.mass.pdf
        if self.t < 90 and self.noise > 0.0005:
            self.uncertain = True
        light = v.mean < 0.95 and v.sd < 0.054
        if (self.t <= 100 or self.uncertain) and self.noisy and v.n >= 3 and light:
            self.light_start = True
        if self.light_start and light:
            self.blends += 1
            # With substantial noise, discount the persistent estimate
            # slightly unless early foot slip suggests a weak surface.
            discount = (
                self.use_grip and self.noise > 0.003 and (self.uncertain or self.ground.mean >= 1.0)
            )
            self.grip_adjustments += int(discount)
            weight = 0.45 if discount else 0.50
            self.scale = (self.mass.mean * (1.0 - weight) + v.mean * weight) ** 0.82
        if (
            self.noisy
            and not self.light_start
            and abs(self.mass.mean - 1.0) > 0.04
            and abs(v.mean - 1.0) <= 0.015
            and v.sd < 0.03
        ):
            self.scale = 1.0 + 0.5 * (self.scale - 1.0)
            self.reductions += 1

    def _alert(self, o, q):
        cut = DENSITY["crossing"]
        for i, j in ((0, 3), (3, 0)):
            if (
                q[i + 2] < -0.48
                and q[i] < -0.45
                and q[j + 2] > 0.28
                and self.previous_pose[j + 1] < cut <= q[j + 1]
            ):
                x = np.array(
                    [
                        self.position[0],
                        self.position[1] - self.pitch_offset,
                        o[8],
                        o[9],
                        o[10],
                        q[i],
                        q[i + 1],
                        q[j],
                        q[j + 1],
                        o[11 + i],
                        o[12 + i],
                        o[12 + j],
                    ]
                )
                p = fold_probability(x)
                self.peak = max(self.peak, p)
                if p > 0.54:
                    self.start_pulse = self.t
                    self.rear = i

    def _act_one(self, obs, step):
        u = super()._act_one(obs, step)
        q = self.position[2:]
        if self.active and step > 80 and self.start_pulse < 0:
            self._alert(obs, q)
        self.previous_pose = q
        if self.use_pulse and self.start_pulse >= 0:
            age = step - self.start_pulse
            first, second = PULSE["frames"]
            if age < first + second:
                k = int(age >= first)
                bias = np.roll(PULSE["bias"][k], self.rear)
                self.command = np.clip(u * PULSE["gain"][k] + bias, -1.0, 1.0)
                return self.command.copy()
        return u
