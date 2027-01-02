"""Separate one stable height reset from motion that the step model cannot explain."""

from math import comb

import numpy as np

from crosscheck.policy import Crosscheck, Timing
from outlook.policy import Target
from stride.tracker import Cycle


def fit_step(height):
    """Profile the two level means over all cuts with >=10 samples per side."""
    h = np.asarray(height)
    t = np.arange(1, len(h))
    total = np.cumsum(h)
    left = total[:-1] / t
    right = (total[-1] - total[:-1]) / (len(h) - t)
    # The sum of squares of the observations is common to all cuts.
    explained = t * left**2 + (len(h) - t) * right**2
    cut = int(np.argmax(explained[9:-9]) + 10)
    residual = np.r_[h[:cut] - h[:cut].mean(), h[cut:] - h[cut:].mean()]
    # Median |N(0,2)| is about 0.954. A single jump has little effect.
    sigma = max(0.001, float(np.median(abs(np.diff(h)))) / 0.954)
    blocks = residual.reshape(-1, 10).mean(1)
    z = float(max(abs(blocks)) * np.sqrt(10.0) / sigma)
    jump = float(right[cut - 1] - left[cut - 1])
    normalized = blocks * np.sqrt(10.0) / sigma
    return [cut, jump, sigma, z, float(normalized @ normalized)]


def timely(early, late):
    """Posterior probability that a majority of responses are timely."""
    # Uniform Beta prior. Evaluate the integer beta tail via a binomial sum.
    n = early + late + 1
    return sum(comb(n, k) for k in range(early + 1)) / (1 << n)


class Gate(Timing):
    def trigger(self, t, f, agent, proactive=True):
        cue = super().trigger(t, f, agent, proactive)
        if cue is None or not agent.check_support:
            return cue
        group = agent.opportunity
        agent.support = [
            timely(agent.mass.early, agent.mass.late),
            float(abs(f[4])),
            float(agent.ground.high),
            float(f[0]),
        ]
        if agent.check_timing and group in ("drop", "fold") and agent.support[0] < 0.80:
            self.declined = True
        if agent.check_motion and group == "fold" and abs(f[4]) < 3.0:
            self.declined = True
        if agent.check_ground and group == "light" and f[0] > 1.1 and agent.ground.high < 0.50:
            self.declined = True
        return None if self.declined else cue


class Plateau(Crosscheck):
    allow_step = True
    check_fit = True
    check_support = True
    check_timing = True
    check_motion = True
    check_ground = True

    def _begin(self, o):
        super()._begin(o)
        self.guard = Gate()
        self.fit = None
        self.support = None

    def select(self):
        declined = self.guard.declined
        super().select()
        if self.evidence is None or self.trip >= 0:
            return
        variance, shift = self.evidence
        if variance > 7 or shift <= 0.020:
            return
        self.fit = fit_step(self.history.height)
        if not self.allow_step or (self.check_fit and (self.fit[3] > 3.0 or self.fit[4] > 35.0)):
            return
        # Restore exactly the original phase controller. Only this gait
        # decision changes, before the command at step 210 is issued.

        self.guard.declined = declined
        self.trip = 210
        self.engine = Cycle()
        self.engine.plant = Target(self.engine.plant, 0.90 if self.speed_up else 0.0)
