import unittest
import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

from direct.policy import Walker, torque
from direct.attack import FAMILIES, LANES, METHODS, merit, tournament


class DirectTests(unittest.TestCase):
    def test_ground_and_moment(self):
        airborne = (0., .1, 0., 0., True, 1.)
        ground = (0., 0., 0., 0., False, 1.)
        self.assertIsNone(torque([airborne]*2))
        self.assertIsNone(torque([airborne, ground, airborne]))
        self.assertAlmostEqual(torque([airborne]*3), .31667*9.81/100)

    def test_batch_and_reset(self):
        stream = np.random.default_rng(33).normal(0, .05, (30, 2, 17))
        stream[:, :, 0] += 1.25
        stream[10:20, 1, 13] = 10.
        before = stream.copy()
        agent = Walker()
        actors = [agent.start(), agent.start()]
        for t, obs in enumerate(stream):
            a = agent(obs, t)
            np.testing.assert_array_equal(a, [p(o, t) for p, o in zip(actors, obs)])
            self.assertTrue((abs(a) <= 1).all())
        np.testing.assert_array_equal(stream, before)
        clean = np.zeros(17)
        clean[0] = 1.25
        for p in actors:
            np.testing.assert_array_equal(p(clean, 0), Walker2d()(clean[None], 0)[0])
            self.assertFalse(p.__self__.active)
            self.assertFalse(p.__self__.variance.any())

    def test_original_selection(self):
        seen = {}
        def evaluate(cases):
            for case in cases:
                rows = {m: dict(score=5000, steps=1000) for m in METHODS}
                rows["direct"] = dict(score=1500-case.trial, steps=400 if case.trial == 5 else 500)
                seen[case] = rows
            return [seen[c] for c in cases]
        picked = tournament(408, evaluate)
        self.assertEqual(len(seen), len(FAMILIES)*LANES*8)
        self.assertEqual(len(picked), len(FAMILIES)*LANES)
        self.assertEqual(len({c.seed for c in seen}), len(picked))
        for c in picked:
            self.assertEqual(c.trial, 5)
            self.assertEqual(merit(seen[c]), (True, 3505))
