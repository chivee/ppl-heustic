"""Check both the cause of a positional change and the timing of control."""

import numpy as np

from cadence.model import LOG_THREE, MIN_FRAMES, timing, trend
from plateau.policy import Gate, Plateau


class Recovery(Gate):
    def trigger(self, t, f, agent, proactive=True):
        cue = super().trigger(t, f, agent, proactive)
        if cue is not None and agent.opportunity == "drop":
            agent.timing = timing(agent.bins)
            if agent.update_policy and agent.use_alignment and agent.timing[1] < 0.90:
                self.declined = True
                return None
        return cue


class Cadence(Plateau):
    update_policy = True
    use_alignment = True
    use_trend = True

    def _begin(self, o):
        super()._begin(o)
        self.guard = Recovery()
        self.bins = np.zeros(4, dtype=int)
        self.timing = None
        self.trend = None
        self.speeds = None

    def _sense(self, o, step):
        # At t we can see the response to command t-1. Ignore the first
        # command and small changes whose direction is unreliable.
        if (
            step >= 2
            and (step < 210 or (not self.noisy and self.timing is None))
            and self.engine is None
            and self.opportunity is None
        ):
            du = self.command - self.prior
            uu = du @ du
            if uu > 0.16:
                dv = o[11:] - self.speeds
                r = (dv @ du) / np.sqrt((0.01 + dv @ dv) * (0.001 + uu))
                self.bins[int(r >= -0.60) + int(r >= 0) + int(r >= 0.60)] += 1
        x = super()._sense(o, step)
        self.speeds = o[11:].copy()
        return x

    def select(self):
        super().select()
        if self.trip < 0:
            return
        self.timing = timing(self.bins)
        if self.fit and len(self.history.height) - self.fit[0] >= MIN_FRAMES:
            self.trend = trend(self.history.height, self.fit)
        lagged = self.use_alignment and self.timing[2] > LOG_THREE
        drifting = self.use_trend and self.trend is not None and self.trend > LOG_THREE
        if self.update_policy and (lagged or drifting):
            self.engine = None
            self.trip = -1
            self.guard.declined = True
