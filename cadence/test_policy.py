"""Numerical likelihoods and causal decisions, independent of the new attacks."""

import unittest
from unittest.mock import patch

import numpy as np

from cadence.contest import attack
from cadence.model import LOG_THREE, timing, trend
from cadence.policy import Cadence
from cadence.score import regression
from causes.contest import METHODS, SIZE
from plateau.policy import Plateau


class Tests(unittest.TestCase):
    def test_command_timing(self):
        np.testing.assert_allclose(timing(np.zeros(4)), [0.5, 0.5, 0], atol=1e-10)
        self.assertGreater(timing(np.array([25, 5, 0, 0]))[2], LOG_THREE)
        self.assertLess(timing(np.array([0, 0, 5, 25]))[2], 0)
        self.assertLess(timing(np.array([11, 12, 7, 20]))[1], 0.90)
        self.assertGreater(timing(np.array([3, 8, 4, 14]))[1], 0.90)

    def test_drift(self):
        # Independently integrate the marginal residual using the full matrix.
        x = np.linspace(-0.004, 0.004, 30)
        h = np.r_[np.zeros(180), 0.023 + x]
        t = np.arange(30) * 0.008
        densities = []
        for period in (1.0, 1.5, 2.0, 3.0, 4.0):
            w = t * 2 * np.pi / period
            f = np.c_[np.sin(w), np.cos(w)] * 0.010
            f -= f.mean(0)
            cov = np.eye(len(x)) + f @ f.T / 0.003**2
            r = x / 0.003
            densities.append(
                0.5 * (r @ r - r @ np.linalg.solve(cov, r) - np.linalg.slogdet(cov)[1])
            )
        self.assertAlmostEqual(
            trend(h, [180, 0.023, 0.003, 0, 0]), np.logaddexp.reduce(densities) - np.log(5)
        )
        self.assertLess(trend([0.0] * 210, [91, 0.0, 0.003, 0, 0]), 0)
        wave = np.sin(2 * np.pi * np.arange(210) * 0.008) * 0.012
        self.assertGreater(trend(wave, [91, 0.03, 0.003, 0, 0]), LOG_THREE)

    def test_switch(self):
        act = Cadence().start()
        a = act.__self__
        x = np.r_[1.25, np.zeros(16)]
        for bins, allowed in [([3, 6, 8, 21], True), ([15, 12, 3, 2], False)]:
            act(x, 0)
            self.assertEqual(a.bins.sum(), 0)
            self.assertIsNone(a.timing)
            a.bins[:] = bins
            a.trip = 210
            a.engine = object()
            with patch.object(Plateau, "select"):
                a.select()
            self.assertEqual(a.trip == 210, allowed)
            self.assertEqual(a.engine is not None, allowed)
            self.assertEqual(a.guard.declined, not allowed)

    def test_attack(self):
        def ties(jobs):
            return [{m: {"score": 5000.0, "steps": 1000} for m in METHODS} for _ in jobs]

        log, paths, best = attack(8010, ties)
        self.assertEqual(len(log), 2 * 8 * SIZE)
        self.assertEqual(len({c.seed for c in log}), 2 * SIZE)
        for name, group in paths.items():
            for i, (path, pick) in enumerate(zip(group, best[name], strict=True)):
                self.assertEqual(pick, path[0])
                self.assertEqual(len({c.seed for c in path}), 1)
                p = i // SIZE
                self.assertEqual(pick.lane, i % 24 + p * 24)
                self.assertEqual((pick.seed - 15_500_000_000) // 500_000_000, p)

    def test_recent_shift(self):
        act = Cadence().start()
        a = act.__self__
        for k, evaluate in [(200, False), (179, False), (178, True), (132, True)]:
            act(np.r_[1.25, np.zeros(16)], 0)
            a.history.height = np.r_[np.zeros(k), np.full(210 - k, 0.04)]
            a.fit = [k, 0.04, 0.003, 1, 5]
            a.trip = 210
            with patch.object(Plateau, "select"):
                a.select()
            self.assertEqual(a.trend is not None, evaluate)
            self.assertEqual(a.trip, 210)

    def test_history(self):
        s = regression()
        self.assertEqual(s["four"]["full"], 4)
        self.assertEqual([s[k]["solved"] for k in ("six", "nine", "plateau")], [6, 9, 1])
