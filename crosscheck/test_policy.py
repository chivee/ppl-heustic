"""Verify the new decisions without accessing blind records."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from causes.contest import METHODS, SIZE
from crosscheck.contest import attack
from crosscheck.policy import Crosscheck, Timing
from crosscheck.score import regression
from outlook.policy import Intervention


class PolicyTest(unittest.TestCase):
    def test_gate(self):
        def trigger(group, opened, lag):
            q = Timing()
            a = SimpleNamespace(
                opportunity=group,
                require_launch=True,
                launch=opened,
                require_delivery=True,
                mass=SimpleNamespace(lag_chance=lag),
            )
            with patch.object(Intervention, "trigger", return_value=(3, 11.0)):
                cue = q.trigger(94, np.zeros(30), a)
            self.assertEqual(q.declined, cue is None)
            return cue is not None

        self.assertFalse(trigger("drop", False, 0.3))
        self.assertTrue(trigger("drop", True, 0.3))
        self.assertTrue(trigger("fold", False, 0.2))
        self.assertFalse(trigger("fold", True, 0.6))
        self.assertTrue(trigger("light", False, 0.9))

    def test_early_evidence_is_frozen(self):
        act = Crosscheck().start()
        a = act.__self__
        x = np.r_[1.25, np.zeros(16)]
        act(x, 0)
        with patch.object(a.mass, "observe"):
            for t in range(1, 12):
                act(x, t)
            self.assertIsNone(a.opening)
            a.mass.early = 8
            act(x, 12)
            a.mass.late = 9
            act(x, 13)
            self.assertEqual(a.opening, (0, 8))
            self.assertFalse(a.launch)
        act(x, 0)
        self.assertIsNone(a.opening)
        self.assertFalse(a.launch)

    def test_use_and_restore(self):
        # Isolate the phase branch from the automatic gait selection.
        act = Crosscheck().start()
        a = act.__self__
        x = np.r_[1.25, np.zeros(16)]
        act(x, 0)
        a.engine = SimpleNamespace(track=lambda *args: np.zeros(6))
        a.tilt.bias = 0.04
        a.tilt.observe = lambda *args: None
        act(x, 1)
        self.assertAlmostEqual(a.pitch, 0)
        self.assertAlmostEqual(a.tilt.bias, 0.04)
        y = x.copy()
        y[0] += 0.08
        act(y, 2)
        self.assertAlmostEqual(a.pitch, 0.04)
        self.assertEqual(a.corrected, 1)
        self.assertAlmostEqual(a.tilt.bias, 0.04)
        act(x, 0)
        self.assertEqual(a.corrected, 0)
        self.assertAlmostEqual(a.shift, 0)

    def test_attack(self):
        def ties(jobs):
            return [{m: {"steps": 1000, "score": 5000.0} for m in METHODS} for _ in jobs]

        log, paths, best = attack(9125, ties)
        self.assertEqual(len(log), 8 * SIZE)
        self.assertEqual(len({c.seed for c in log}), SIZE)
        for name, group in paths.items():
            for path, c in zip(group, best[name], strict=True):
                self.assertEqual(c, path[0])
                self.assertEqual(len({v.seed for v in path}), 1)
                self.assertTrue(14_500_000_000 <= c.seed < 15_000_000_000)

    def test_regression(self):
        r = regression()
        self.assertEqual(r["four"]["full"], 4)
        self.assertEqual([r[k]["solved"] for k in ("six", "nine", "outlook")], [6, 9, 3])
