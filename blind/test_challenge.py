import unittest
import numpy as np
from blind.challenge import (design, perturb, rank, search, holdout, TARGETS,
                             FAMILIES, BUDGET, LANES, REPEATS, RANDOM_N)


class ChallengeTest(unittest.TestCase):
    def test_design_and_replay(self):
        random, bases, repeats = design(42)
        probes = []

        def evaluate(cases):
            probes.extend(cases)
            return [{k: dict(steps=800, score=1000.) for k in TARGETS} for _ in cases]

        winners = search(42, bases, evaluate)
        attacks = holdout(winners, repeats)
        self.assertTrue(all(case.trial == 0 for case in winners))
        self.assertEqual(len(random), len(FAMILIES)*RANDOM_N)
        self.assertEqual(len(probes), sum(BUDGET)*len(FAMILIES)*len(TARGETS)*LANES)
        self.assertEqual(len(attacks), REPEATS*len(winners))
        self.assertEqual(len({x.seed for x in random+bases+attacks}),
                         len(random+bases+attacks))
        for c in probes:
            self.assertTrue(all(0 <= x <= 1 for x in c.point))
        for c in random[::RANDOM_N]:
            a, b, cfg = perturb(c)
            x, y, cfg2 = perturb(c)
            np.testing.assert_array_equal(a, x)
            np.testing.assert_array_equal(b, y)
            self.assertEqual(cfg, cfg2)
            self.assertEqual(a.shape, (1000, 17))

    def test_rank_requires_a_witness(self):
        result = dict(raw=dict(steps=100, score=350),
                      release=dict(steps=950, score=4050),
                      threshold=dict(steps=700, score=4000))
        self.assertEqual(rank(result, "raw"), (True, 3700))
        result["release"]["steps"] = 899
        self.assertEqual(rank(result, "raw"), (False, 3700))
