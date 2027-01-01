import unittest
import numpy as np
from robust.challenge import (FAMILIES, SEARCH, LANES, REPEATS, BUDGET, design, perturb,
                              merit, tournament)


class ChallengeTests(unittest.TestCase):
    def test_design(self):
        batches = []
        def fake(cases):
            batches.append(cases)
            return [{m: dict(score=100, steps=100) for m in SEARCH} for _ in cases]
        winners, fresh = tournament(777, fake)
        n = len(FAMILIES)*LANES
        self.assertEqual([len(c) for c in batches], [n*k for k in (*BUDGET, REPEATS)])
        self.assertTrue(all(c.trial == 0 for c in winners))
        self.assertEqual(len({c.seed for c in fresh+winners}), n*(REPEATS+1))
        for i, c in enumerate(fresh):
            self.assertEqual(c.point, winners[i//REPEATS].point)
            self.assertGreaterEqual(c.seed, 2200000000)
        for c in fresh[::REPEATS*LANES]:
            noise, delay, physics = perturb(c)
            self.assertEqual(noise.shape, (1000, 17))
            self.assertEqual(delay.dtype, bool)
            np.testing.assert_array_equal(noise, perturb(c)[0])
            if c.family == "latency":
                self.assertFalse(noise.any())
            if c.family == "offset":
                self.assertFalse(delay.any())

    def test_merit(self):
        rows = dict(full=dict(steps=200, score=500), threshold=dict(steps=999, score=4800),
                    raw=dict(steps=888, score=5200))
        self.assertEqual(merit(rows), (True, 4700))
        rows["threshold"]["steps"] = 800
        self.assertEqual(merit(rows), (False, 4700))
