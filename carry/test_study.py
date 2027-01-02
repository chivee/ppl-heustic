import unittest
from unittest.mock import patch

import numpy as np

from carry.policy import Smooth
from carry.score import summary
from carry.study import FAMILIES, METHODS, N, search
from inertia.posterior import SCALES
from pressure.model import Always


class StudyTests(unittest.TestCase):
    def test_attack_path(self):
        def evaluate(cases):
            for c in cases:
                r = {m: {"score": 0.0, "steps": 1000} for m in METHODS}
                r["smooth"].update(score=100.0, light=0, free=0)
                r["median5"]["score"] = 900.0 if c.trial in (2, 6) else 0.0
                r["threshold"]["score"] = 9000.0 if c.trial == 5 else 0.0
                yield r

        log, picks = search(17, evaluate)
        self.assertEqual(len(log), 8 * N * len(FAMILIES))
        self.assertEqual(len({c.seed for c in log}), len(picks))
        self.assertTrue(all(c.trial == 2 for c in picks))
        report = summary(log, picks)
        self.assertEqual(report["results"]["attacked"]["all"]["wins_all"], 0)
        for name, r in report["comparisons"].items():
            self.assertEqual(r["pass"], name != "median5")
            self.assertEqual(r["mean"], -800 if name == "median5" else 100)

    def test_reset_and_hysteresis(self):
        act = Smooth().start()
        o = np.zeros(17)
        o[0] = 1.2
        act(o, 0)
        policy = act.__self__
        with patch.object(Always, "_response"):
            policy.load, policy.relax = 0.91, True
            policy._response(o, 200)
            self.assertTrue(policy.underload)
            policy.load, policy.relax = 0.96, False
            policy._response(o, 201)
            self.assertTrue(policy.relax)
            policy.load, policy.relax = 0.99, False
            policy._response(o, 202)
            self.assertFalse(policy.relax)
            self.assertFalse(policy.underload)
            policy.heavy_at = 24
            policy.underload = True
        act(o, 0)
        self.assertFalse(policy.underload)
        self.assertEqual(policy.heavy_at, 0)

    def test_mass_veto_uses_measurements(self):
        act = Smooth().start()
        o = np.zeros(17)
        o[0] = 1.2
        act(o, 0)
        p = act.__self__
        with patch.object(Always, "_response"):
            p.mass.n = 31
            p.mass.weight[:] = 0
            p.mass.weight[-1] = 1
            p._response(o, 200)
            self.assertEqual(p.heavy_at, 31)
            p.mass.weight[:] = 0
            p.mass.weight[np.argmin(abs(SCALES - 1.0))] = 1
            for i in range(9):
                p.free = p.relax = True
                p.mass.n = 31 + i
                p._response(o, 500 + i)
                self.assertEqual(p.free, i == 8)
                self.assertEqual(p.relax, i == 8)
