import unittest
from statistics import median

import numpy as np
from estimator.controls import Hold, Rolling, ShadowMass, Reference
from estimator.score import paired
from estimator.study import conditions, METHODS, N


class StudyTests(unittest.TestCase):
    def test_window_and_timing(self):
        r = Rolling(5)
        r.observe(1, 0.0, 1.0, 1.0, 0.01)
        r.observe(2, 0.2, -0.2, 0.4, 0.01)
        self.assertEqual(r.n, 0)
        r.observe(3, 0.5, 2.0, 0.45, 0.01)
        self.assertAlmostEqual(r.mean, 0.9)
        for t, v in enumerate([0.85, 0.9, 1.15, 0.88, 1.08, 1.1, 1.05], start=4):
            r.observe(t, 1.0, v, 1.0, 0.01)
        self.assertAlmostEqual(r.mean, median([1.15, 0.88, 1.08, 1.1, 1.05]))
        self.assertEqual(r.n, 8)

    def test_same_measurements(self):
        shadow = ShadowMass()
        for t in range(1, 16):
            shadow.observe(t, 1.0, 0.84, 1.12, 0.01)
        self.assertAlmostEqual(shadow.mean, 0.84, delta=0.01)
        self.assertAlmostEqual(shadow.short.mean, 0.84)
        self.assertAlmostEqual(shadow.long.mean, 0.84)
        ref = Reference()
        ref._begin(np.r_[1.25, np.zeros(16)])
        ref.mass = shadow
        ref.compensate()
        self.assertFalse(ref.active)
        self.assertEqual(ref.scale, 1.0)

    def test_hold_keeps_last_command_scale(self):
        model = Hold()
        model._begin(np.r_[1.25, np.zeros(16)])
        model.mass.mean = 0.83
        model.mass.n = 5
        model.mass.sd = 0.09
        model.compensate()
        self.assertEqual(model.scale, 1.0)
        model.mass.sd = 0.01
        model.compensate()
        self.assertAlmostEqual(model.scale, 0.83**0.82)
        model.mass.sd = 0.1
        model.mass.mean = 1.1
        model.compensate()
        self.assertAlmostEqual(model.scale, 0.83**0.82)

    def test_strata(self):
        items = []
        for spec in conditions(17):
            scores = {m: dict(score=17.0) for m in METHODS}
            scores["adaptive"]["score"] = 20.0
            scores["hold"]["score"] = 13.0
            items.append(dict(spec=spec, rows=scores))
        self.assertEqual(len({r["spec"]["seed"] for r in items}), 5 * N)
        stats = paired(items)
        self.assertAlmostEqual(stats["adaptive_minus_median5"]["low"], 3.0)
        self.assertAlmostEqual(stats["adaptive_minus_median15"]["high"], 3.0)
        self.assertAlmostEqual(stats["hold_minus_adaptive"]["high"], -7.0)
