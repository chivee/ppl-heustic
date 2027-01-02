"""One decision after command 405, using only this episode's public history."""

import json
from pathlib import Path

import numpy as np

from cadence.policy import Cadence
from drive.actions import Feedback
from drive.mass import WIDTH, features, measurement, posterior
from inertia.posterior import SCALES
from sole.policy import DECIDE

ROOT = Path(__file__).resolve().parent
SENSOR = json.loads((ROOT / "sensor.json").read_text())
SETTINGS = json.loads((ROOT / "settings.json").read_text())


def choose(p):
    # Expected advantage of fast feedback over continuing the safe policy.
    return "fast" if p * SETTINGS["gain"] > (1 - p) * SETTINGS["cost"] else "safe"


class Drive(Cadence):
    estimator = "recent"

    def _begin(self, o):
        super()._begin(o)
        self.commands = np.zeros((WIDTH, 6))
        self.estimates = None
        self.reading = None
        self.selected = None

    def _act_one(self, o, t):
        u = super()._act_one(o, t)
        if DECIDE - WIDTH < t < DECIDE and self.trip == 210:
            self.commands[t - DECIDE + WIDTH - 1] = u
        return u

    def adjust(self):
        super().adjust()
        if self.trip != 210 or self.choice == "stay":
            return
        self.commands[-1] = self.command
        self.reading = measurement(features(self.window, self.commands), SENSOR)
        old = self.mass.pdf
        self.estimates = {
            "recent": posterior(self.reading, SENSOR["sigma"]),
            "impulse": (float(old.mean), float(old.weight[SCALES < 0.96].sum())),
            "short": posterior(self.mass.mean, SENSOR["short"]),
            "hybrid": posterior(self.load, SENSOR["hybrid"]),
        }
        self.selected = choose(self.estimates[self.estimator][1])
        self.apply(self.selected)

    def apply(self, choice):
        setting = SETTINGS[choice]
        if setting is not None:
            self.engine = Feedback(self.engine, setting)
