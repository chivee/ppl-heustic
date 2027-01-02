"""Choose whether to change gait from early timing, noise and load evidence."""

import numpy as np

from estimator.controls import Point
from sole.model import WIDTH, features, posterior
from sole.policy import DECIDE, MODEL, Adjustment
from stride.policy import Stride
from stride.tracker import Cycle

SWITCH = 210


class Router(Stride):
    track_lag = False
    start_at = 1001
    use_route = True
    use_contact = True
    use_adjustment = True

    def _begin(self, o):
        super()._begin(o)
        self.offset = max(abs(o[0] - 1.25) / 0.021, abs(o[1]) / 0.023)
        self.start_noise = []
        self.start_mass = []
        self.window = np.zeros((WIDTH, 19))
        self.choice = "stay"
        self.belief = None
        self.qualified = False

    def compensate(self):
        # Keep the short-memory controller until the switch.
        Point.compensate(self)

    def select(self):
        std = np.sqrt(np.quantile(self.start_noise, 0.85))
        normal = abs(np.median(self.start_mass) - 1.0) < 0.04
        self.qualified = bool(
            self.active
            and self.noisy
            and self.offset < 1
            and 0.0001 < std < 0.010
            and normal
            and self.mass.late == 0
        )
        if self.use_route and self.qualified:
            self.engine = Cycle()
            self.trip = SWITCH

    def adjust(self):
        f = features(self.window)
        mu, w = posterior(f, MODEL)
        self.belief = (mu, *w)
        if not self.use_adjustment or f[3] > 0.012:
            return
        # Shorten the forward projection on a possibly slippery surface or
        # with a sizeable tilt correction. Otherwise target a higher speed.
        cautious = (self.use_contact and w[0] > 0.35) or abs(self.pitch) > 0.025
        self.choice = "shorter" if cautious else "faster"
        self.engine.plant = Adjustment(self.engine.plant, cautious)

    def _act_one(self, o, t):
        if t == SWITCH:
            self.select()
        u = super()._act_one(o, t)
        if 10 <= t < SWITCH:
            self.start_noise.append(self.noise)
            if t < 105:
                self.start_mass.append(self.mass.pdf.mean)
        if self.trip >= 0 and DECIDE - WIDTH < t <= DECIDE:
            row = self.window[t - DECIDE + WIDTH - 1]
            row[:8] = self.position
            row[1] -= self.pitch_offset
            row[8:17] = o[8:]
            row[17:] = self.mass.mean, self.noise
            if t == DECIDE:
                self.adjust()
        return u
