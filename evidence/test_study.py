import unittest

import numpy as np

from evidence.model import QuickMass
from evidence.score import describe, differences, paired
from evidence.study import METHODS, conditions
from inertia.posterior import Mass


class StudyTests(unittest.TestCase):
    def test_no_change_on_weak_or_startup_measurement(self):
        q, original = QuickMass(), Mass()
        for t in range(60):
            width = 0.006 if t < 25 else 0.02
            for estimator in (q, original):
                estimator.observe(t, 0.5, 0.56, 0.48, width)
            np.testing.assert_array_equal(q.weight, original.weight)
        q.observe(100, 0.4, 0.34, 0.34, 0.01)
        self.assertAlmostEqual(q.weight.sum(), 1.0)
        self.assertLess(q.mean, original.mean)

    def test_last_estimate_carried(self):
        observation = dict(
            quick=1.0, adaptive=1.125, median5=0.9375, quick_sd=0.021, adaptive_sd=0.2
        )
        rows = {m: dict(score=500.0 if m == "quick" else 375.0, steps=31) for m in METHODS}
        rows["reference"]["measurements"] = {"last": observation}
        record = dict(mass=1.0, rows=rows)
        self.assertEqual(differences(record), [0.125, 0.0625, 125, 125])
        data = [record | dict(spec=s) for s in conditions(122)]
        out = paired(data)
        for i, k in enumerate(out):
            self.assertAlmostEqual(out[k]["low"], differences(record)[i])
            self.assertAlmostEqual(out[k]["high"], differences(record)[i])
        self.assertEqual(describe(data)["observed"]["100"]["n"], 0)
