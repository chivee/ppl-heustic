"""Small causal, selection, and regression checks independent of blind outcomes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from balance.safety import Guard
from causes.contest import METHODS, SIZE
from outlook.contest import attack
from outlook.development.paired import estimate
from outlook.evidence import History, context
from outlook.policy import VALUES, Outlook, Target
from outlook.score import regression


class PolicyTest(unittest.TestCase):
    def test_noise_and_shift_are_distinct(self):
        def check(late_noise, bias):
            hist = History()
            o = np.zeros(17)
            o[9] = 0.15
            mass = SimpleNamespace(weight=np.full(49, 1 / 49))
            for t in range(210):
                o[0] = 1.25 + 0.008 * t * o[9] + (bias if t >= 80 else 0)
                hist.observe(o, mass, (0.001 if t < 105 else late_noise) ** 2)
            self.assertAlmostEqual(hist.persistent, 18 / 49)
            return hist.stability()

        quiet, high = check(0.001, 0.045)
        change, center = check(0.009, 0.0)
        self.assertAlmostEqual(quiet, 0.0)
        self.assertAlmostEqual(center, 0.0)
        self.assertGreater(change, 7)
        self.assertGreater(high, 0.02)

    def test_support(self):
        self.assertEqual(context(100, 3, [0.83, 0, 3, 0.30, -2], False, 5, 0), "drop")
        self.assertEqual(context(100, 3, [0.98, 0, 3, 0.30, -2], False, 5, 0), "timing")
        self.assertEqual(context(600, 14, [1.05, 0.1, 6, 0.2, -7], True, 3, 0), "fold")
        self.assertEqual(context(600, 14, [1.05, 0.1, 6, 0.2, -7], False, 3, 0), "uncertain_timing")
        self.assertEqual(context(210, 6, [1.0, 0.1, 5, -1.0, -5], True, 0, 0.7), "light")
        self.assertEqual(context(210, 6, [1.0, 0.1, 5, -1.0, -5], True, 0, 0.4), "ambiguous")
        self.assertEqual(
            {k for k, v in VALUES.items() if v["n"] >= 3 and v["utility"] > 0},
            {"fold", "drop", "light"},
        )

    def test_one_worst_paired_outcome_per_seed(self):
        data = [("mixed", 0, d) for d in (700, 800, -200)] + [("mixed", 1, 600)]
        s = estimate(data)["mixed"]
        self.assertEqual((s["n"], s["wins"], s["mean"], s["utility"]), (2, 1, 200.0, -25.0))

    def test_guard_decline_persists_only_this_episode(self):
        factory = Outlook()
        a, b = factory.start(), factory.start()
        x = np.r_[1.25, np.zeros(16)]
        for f in (a, b):
            f(x, 0)
        left, right = a.__self__, b.__self__
        left.active = True
        with patch.object(Guard, "trigger", return_value=(6, 20.0)) as trigger:
            for t in range(1, 216):
                a(x, t)
            self.assertEqual(trigger.call_count, 1)
        self.assertIsNotNone(left.opportunity)
        self.assertTrue(left.guard.declined)
        self.assertEqual(left.trip, -1)
        self.assertIsNone(right.opportunity)
        a(x, 0)
        self.assertIsNone(left.opportunity)
        self.assertFalse(left.guard.declined)
        self.assertEqual(left.history.count, 1)

    def test_high_grip_is_also_risky(self):
        for w, expected in [([0.7, 0.2, 0.1], 0.9), ([0.1, 0.2, 0.7], 0.9), ([0.2, 0.6, 0.2], 1.3)]:
            a = Outlook()
            a.window = None
            a.pitch = 0.0
            a.engine = SimpleNamespace(plant=SimpleNamespace(speed=0.9))
            with (
                patch("outlook.policy.features", return_value=np.zeros(4)),
                patch("outlook.policy.posterior", return_value=(1.0, w)),
            ):
                a.adjust()
                self.assertEqual(a.engine.plant.speed, expected)
                a.use_contact = False
                a.adjust()
                self.assertEqual(a.engine.plant.speed, 1.30)

    def test_speed(self):
        x = np.arange(17, dtype=float)[None, :]
        y = Target(lambda s, t: s, 0.9)(x, 211)
        self.assertAlmostEqual(y[0, 8], 7.1)
        self.assertEqual(x[0, 8], 8.0)
        self.assertEqual(np.count_nonzero(y != x), 1)

    def test_attack(self):
        def ties(batch):
            return [{m: {"steps": 1000, "score": 5000.0} for m in METHODS} for _ in batch]

        log, paths, best = attack(9125, ties)
        self.assertEqual(len(log), 8 * SIZE)
        self.assertEqual(len({c.seed for c in log}), SIZE)
        for name, group in paths.items():
            for path, c in zip(group, best[name], strict=True):
                self.assertEqual(c, path[0])
                self.assertEqual(len({v.seed for v in path}), 1)
                self.assertTrue(14_000_000_000 <= c.seed < 14_500_000_000)

    def test_regression(self):
        hist = regression()
        self.assertEqual([hist[k]["solved"] for k in ("six", "four", "nine")], [6, 4, 9])
