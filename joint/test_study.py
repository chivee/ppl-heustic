import unittest

import numpy as np

from joint.policy import Joint
from joint.score import summary
from joint.study import FAMILIES, METHODS, N, search


class Tests(unittest.TestCase):
    def test_shared_offset_and_recovery(self):
        o = np.zeros(17)
        o[0] = 1.25
        o[3] = 0.012
        act = Joint().start()
        for t in range(40):
            act(o, t)
        x = o.copy()
        x[:2] += [0.052, -0.074]
        for t in range(40, 49):
            act(x, t)
        policy = act.__self__
        self.assertGreater(policy.probability, 0.9)
        self.assertGreater(policy.offset[0], 0.025)
        self.assertLess(policy.offset[1], -0.035)
        for t in range(49, 95):
            act(o, t)
        self.assertLess(np.max(abs(policy.offset)), 0.01)
        act(o, 0)
        self.assertEqual(policy.uses, 0)
        self.assertFalse(policy.follow)
        np.testing.assert_array_equal(policy.offset, np.zeros(2))

    def test_adaptive_search(self):
        def evaluate(cases):
            for c in cases:
                r = {m: {"steps": 1000, "score": 0.0} for m in METHODS}
                for m in METHODS[3:]:
                    r[m].update(uses=10, before=[0.1, 0.2], after=[0.05, 0.06])
                r["joint"]["score"] = 10.0
                r["median5"]["score"] = 30.0 if c.trial in (1, 7) else 0.0
                r["uncorrected"]["score"] = 100.0 if c.trial == 4 else 0.0
                yield r

        log, picks = search(731, evaluate)
        self.assertEqual(len({c.seed for c in log}), N * len(FAMILIES))
        self.assertTrue(all(c.trial == 1 and c.seed >= 9_000_000_000 for c in picks))
        row = summary(log, picks)
        self.assertEqual(row["comparisons"]["median5"]["mean"], -20.0)
        self.assertEqual(row["initial_comparisons"]["median5"]["mean"], 2.5)
        self.assertTrue(row["comparisons"]["uncorrected"]["pass"])
        errors = row["results"]["attacked"]["all"]["errors"]["joint"]
        np.testing.assert_allclose(errors["before"], [0.01, 0.02])
