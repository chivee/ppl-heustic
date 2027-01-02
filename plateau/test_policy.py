"""Synthetic decisions, causal reset and historical checks. No blind inputs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from causes.contest import METHODS, SIZE
from crosscheck.policy import Timing
from plateau.contest import attack
from plateau.policy import Gate, Plateau, fit_step, timely
from plateau.score import regression


class PolicyTest(unittest.TestCase):
    def test_flat_and_drifting_levels(self):
        h = np.zeros(210)
        h[91:] = 0.05
        cut, jump, sigma, z, q = fit_step(h)
        self.assertEqual(cut, 91)
        self.assertAlmostEqual(jump, 0.05)
        self.assertEqual(sigma, 0.001)
        self.assertLess(max(z, q), 1e-10)
        for k in (10, 200):
            self.assertEqual(fit_step(np.r_[np.ones(k), np.zeros(210 - k)])[0], k)
        noise = np.random.default_rng(221).normal(0, 0.003, 210)
        rng = np.random.default_rng(221)
        trials = [fit_step(-h + rng.normal(0, 0.003, 210)) for _ in range(300)]
        # Some noisy steps will be missed, even with Gaussian residuals.
        accepted = sum(z <= 3 and q <= 35 for _, _, _, z, q in trials)
        self.assertTrue(240 <= accepted < 300, accepted)
        _, _, _, z, q = fit_step(noise + np.linspace(-0.04, 0.04, 210))
        self.assertGreater(z, 3)
        self.assertGreater(q, 35)

    def test_beta(self):
        self.assertEqual(timely(0, 0), 0.5)
        self.assertEqual(timely(1, 0), 0.75)
        self.assertEqual(timely(2, 0), 0.875)
        for e in range(11):
            self.assertAlmostEqual(timely(e, 8) + timely(8, e), 1.0)

    def test_trigger(self):
        def trigger(group, e=8, l=1, spin=4, z=1.0, high=0.4):
            guard = Gate()
            a = SimpleNamespace(
                opportunity=group,
                mass=SimpleNamespace(early=e, late=l),
                ground=SimpleNamespace(high=high),
                check_timing=True,
                check_motion=True,
                check_ground=True,
                check_support=True,
            )
            with patch.object(Timing, "trigger", return_value=(3, 11.0)):
                cue = guard.trigger(100, [z, 0, 0, 0, spin], a)
            self.assertEqual(guard.declined, cue is None)
            self.assertEqual(a.support, [timely(e, l), abs(spin), high, z])
            return cue is not None

        self.assertFalse(trigger("drop", 2, 3))
        self.assertTrue(trigger("drop"))
        self.assertTrue(trigger("fold", spin=-3))
        self.assertFalse(trigger("fold", spin=2.9))
        self.assertFalse(trigger("light", z=1.2))
        self.assertTrue(trigger("light", z=1.2, high=0.5))
        self.assertTrue(trigger("light", z=1.0))

    def test_route(self):
        x = np.r_[1.25, np.zeros(16)]
        act = Plateau().start()
        a = act.__self__
        for h, accept in [
            (np.r_[np.zeros(100), np.full(110, 0.04)], True),
            (np.linspace(0, 0.05, 210), False),
        ]:
            act(x, 0)
            self.assertIsNone(a.fit)
            self.assertIsNone(a.support)
            a.active = a.noisy = True
            a.start_noise = [0.003**2] * 200
            a.start_mass = [1.0] * 95
            a.history.noise = [0.003] * 210
            a.history.height = h
            a.select()
            self.assertEqual(a.trip == 210, accept)
            self.assertEqual(a.engine is not None, accept)
            self.assertEqual(a.guard.declined, not accept)
            a.support = [1, 2, 3, 4]

    def test_attack(self):
        def ties(jobs):
            return [{m: {"steps": 1000, "score": 5000.0} for m in METHODS} for _ in jobs]

        log, paths, best = attack(918, ties)
        self.assertEqual(len(log), 8 * SIZE)
        self.assertEqual(len({c.seed for c in log}), SIZE)
        for name, group in paths.items():
            for path, c in zip(group, best[name], strict=True):
                self.assertEqual(c, path[0])
                self.assertEqual(len({v.seed for v in path}), 1)
                self.assertTrue(15_000_000_000 <= c.seed < 15_500_000_000)

    def test_regression(self):
        r = regression()
        self.assertEqual(r["four"]["full"], 4)
        self.assertEqual([r[k]["solved"] for k in ("six", "nine")], [6, 9])
