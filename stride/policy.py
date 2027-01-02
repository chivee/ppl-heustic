"""A phase-dependent controller with distinct load and pitch estimates."""

from envpool.mujoco.gym.heuristic import Walker2d

from causes.observer import Ground, Tilt
from estimator.controls import Point
from rescue.policy import Parallel
from stride.tracker import Cycle


class Evidence(Parallel):
    """Count informative impulses on which only one command timing agrees."""

    def __init__(self):
        super().__init__()
        self.early = self.late = 0

    def observe(self, t, x, y, z, std):
        super().observe(t, x, y, z, std)
        if abs(x) < 0.12:
            return
        if abs(z - x) < 0.035 and abs(y - x) > 0.078:
            self.late += 1
        if abs(y - x) < 0.035 and abs(z - x) > 0.078:
            self.early += 1

    @property
    def lag_chance(self):
        return (0.5 + self.late) / (1.0 + self.late + self.early)


class Stride(Point):
    start_at = 300
    track_mass = True
    track_bias = True
    track_grip = True
    local_feedback = True
    track_phase = True
    track_lag = True

    def __init__(self):
        super().__init__(5)

    def _begin(self, o):
        super()._begin(o)
        self.mass = Evidence()
        self.tilt = Tilt()
        self.ground = Ground()
        self.uncertain = self.light_start = False
        self.blends = self.corrections = self.conflicts = self.mixed = 0
        self.engine = None
        self.trip = -1
        self.using_pdf = 0
        self.load = 1.0
        self.pitch = 0.0

    def _response(self, o, t):
        self.t = t
        if t and self.noisy:
            self.tilt.observe(self.prev, o, t, self.noise)
        if t <= 104:
            self.ground.observe(o, t)
        super()._response(o, t)

    def compensate(self):
        super().compensate()
        if not self.track_mass:
            return
        # The startup follows the light-load part of Rescue without
        # suppressing short-window corrections on a normal load.
        v = self.mass.pdf
        if self.t < 90 and self.noise > 0.0005:
            self.uncertain = True
        light = v.mean < 0.95 and v.sd < 0.054
        if (self.t <= 100 or self.uncertain) and self.noisy and v.n >= 3 and light:
            self.light_start = True
        if self.light_start and light:
            self.blends += 1
            discount = (
                self.track_grip
                and self.noise > 0.003
                and (self.uncertain or self.ground.mean >= 1.0)
            )
            if abs(self.mass.mean - v.mean) > 0.12:
                self.conflicts += 1
                w = 0.8
            else:
                self.corrections += int(discount)
                w = 0.45 if discount else 0.5
            self.scale = (self.mass.mean * (1.0 - w) + v.mean * w) ** 0.82

    def _act_one(self, o, t):
        early = (
            t >= 265
            and self.track_lag
            and self.noisy
            and self.mass.late >= 2
            and self.mass.lag_chance > 0.075
        )
        if (
            t == 0
            or not self.track_phase
            or (self.engine is None and ((t < self.start_at and not early) or not self.active))
        ):
            u = super()._act_one(o, t)
            # Mix only for uncertain command timing already present at launch.
            # If a delay starts later, older timely impulses are stale.
            if (
                self.track_lag
                and not self.noisy
                and self.active
                and 1 < t < 160
                and (t < 12 or self.mixed)
            ):
                nominal = 1.0 - self.mass.lag_chance
                raw = Walker2d.__call__(self, o[None], t)[0]
                self.command = (1.0 - nominal) * u + nominal * raw
                self.mixed += 1
                return self.command.copy()
            return u
        y = self._sense(o, t)
        if self.engine is None:
            self.engine = Cycle(self.local_feedback)
            self.trip = t
        x = o.copy()
        x[0] = y[0]
        self.pitch = self.tilt.bias if self.track_bias else self.pitch_offset
        x[1] -= self.pitch
        x[1:8] += y[1:8] - o[1:8]
        v = self.mass.pdf
        use = self.track_mass and v.sd < 0.035
        self.using_pdf += int(use)
        self.load = v.mean if use else self.mass.mean
        u = self.engine.track(x, t, self.load, self.command)
        self.prior, self.command = self.command, u.copy()
        return u
