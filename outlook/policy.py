"""One causal controller. Search, reward comparisons and fitting are offline."""

import json
from pathlib import Path

from balance.policy import Balance
from balance.safety import Guard
from outlook.evidence import History, context
from sole.policy import MODEL, features, posterior

VALUES = json.loads(Path(__file__).with_name("values.json").read_text())


class Intervention(Guard):
    def trigger(self, t, f, agent, proactive=True):
        cue = super().trigger(t, f, agent, proactive)
        if cue is None:
            return None
        group = context(t, cue[0], f, agent.noisy, agent.mass.late, agent.history.persistent)
        agent.opportunity = group
        # The paired estimate assumes no subsequent switch in either arm.
        worth = VALUES[group]["utility"] > 0 and VALUES[group]["n"] >= 3
        if (
            (agent.use_value and not worth)
            or not agent.accept
            or (cue[0] >= 14 and not agent.anticipate)
        ):
            self.declined = True
            return None
        return cue


class Target:
    def __init__(self, plant, speed):
        self.plant = plant
        self.speed = speed

    def __call__(self, o, t):
        y = o.copy()
        y[:, 8] -= self.speed
        return self.plant(y, t)


class Outlook(Balance):
    accept = True
    anticipate = True
    use_value = True
    use_stability = True
    speed_up = True

    def _begin(self, o):
        super()._begin(o)
        self.history = History()
        self.guard = Intervention()
        self.opportunity = None
        self.evidence = None

    def _sense(self, o, step):
        x = super()._sense(o, step)
        if self.engine is None and self.opportunity is None:
            self.history.observe(o, self.mass.pdf, self.noise)
        return x

    def select(self):
        if self.opportunity is not None:
            return
        super().select()
        if self.engine is None:
            return
        change, shift = self.history.stability()
        self.evidence = [change, shift]
        if self.use_stability and (change > 7 or shift > 0.020):
            self.trip = -1
            self.engine = None
            self.guard.declined = True
            return
        self.engine.plant = Target(self.engine.plant, 0.90 if self.speed_up else 0.0)

    def adjust(self):
        f = features(self.window)
        mu, w = posterior(f, MODEL)
        self.belief = (mu, *w)
        if not self.use_adjustment or not self.speed_up or f[3] > 0.012:
            return
        # Slipping and braking too sharply both make a higher target risky.
        cautious = (self.use_contact and max(w[0], w[2]) > 0.35) or abs(self.pitch) > 0.025
        self.choice = "hold" if cautious else "faster"
        if not cautious:
            self.engine.plant.speed = 1.3
