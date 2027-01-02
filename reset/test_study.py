import unittest
from unittest.mock import patch

import numpy as np

from joint.policy import Joint
from reset.policy import Reset
from reset.study import METHODS, N, search, summary


class Tests(unittest.TestCase):
    def test_edge(self):
        x = np.zeros(17)
        x[0] = 1.25
        p = Reset().start().__self__
        p._begin(x)
        p.follow = True
        y = x.copy()
        y[0] += 0.06
        y[1] -= 0.04
        with patch.object(Joint, "_response"):
            p.prev = x
            p._response(y, 110)
            np.testing.assert_allclose(p.offset, [0.06, -0.04])
            p.prev = y
            p._response(y, 140)
            np.testing.assert_allclose(p.offset, [0.06, -0.04])
            p._response(x, 156)
            self.assertEqual(p.clearances, 1)
            np.testing.assert_allclose(p.offset, 0.0)
        p._begin(x)
        self.assertEqual(p.clearances, 0)

    def test_original_seed(self):
        def evaluate(cases):
            for c in cases:
                r = {m: {"score": 10.0, "steps": 1000, "count": 0} for m in METHODS}
                r["reset"]["score"] = 5.0 if c.trial in (2, 6) else 25.0
                r["raw"]["score"] = 100.0 if c.trial == 0 else 10.0
                yield r

        log, best = search(517, evaluate)
        self.assertTrue(all(c.trial == 2 and c.seed >= 9_500_000_000 for c in best))
        self.assertEqual(len({c.seed for c in log}), N)
        result = summary(log, best)
        self.assertEqual(result["initial"]["comparisons"]["median5"]["mean"], 10.0)
        self.assertEqual(result["attacked"]["comparisons"]["median5"]["mean"], -5.0)
        self.assertIsNone(result["attacked"]["late_errors"]["joint"])
