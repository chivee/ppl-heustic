import unittest

import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

from blind.observer import WalkerPolicy


class ObserverTest(unittest.TestCase):
    def setUp(self):
        self.clean = np.zeros(17)
        self.clean[0] = 1.25

    def test_clean_actions_and_reset(self):
        p = WalkerPolicy()
        for t in range(10):
            o = self.clean[None]
            np.testing.assert_array_equal(p(o, t), Walker2d()(o, t))
        p.estimate(self.clean + .1, 0)
        p.estimate(self.clean, 1)
        np.testing.assert_array_equal(p.estimate(self.clean, 0), self.clean)
        self.assertFalse(p.used.any())
        self.assertEqual(p.noise, 0.)

    def test_takeover_per_channel_and_recovery(self):
        p = WalkerPolicy()
        original = self.clean + .1
        first = p.estimate(original, 0)
        np.testing.assert_array_equal(first[:8], self.clean[:8])
        np.testing.assert_allclose(original, self.clean + .1)
        p.estimate(self.clean, 1)
        self.assertTrue(p.used.all())
        saturated = self.clean.copy()
        saturated[9] = 10.
        saturated[0] = 1.4
        self.assertEqual(p.estimate(saturated, 2)[0], 1.4)
        self.assertEqual(p.dropped.tolist(), [True, False])
        p.estimate(self.clean, 3)
        self.assertEqual(p.used.tolist(), [False, True])
        p.estimate(self.clean, 4)
        self.assertTrue(p.used.all())
        for step in range(5, 90):
            final = p.estimate(self.clean, step)
        self.assertFalse(p.used.any())
        np.testing.assert_array_equal(final, self.clean)

    def test_episode_isolation(self):
        data = self.clean + np.random.default_rng(5).normal(0, .06, (40, 3, 17))
        p = WalkerPolicy()
        actors = [p.start() for _ in range(3)]
        reference = [p.start() for _ in range(3)]
        for t, obs in enumerate(data):
            a = p(obs, t)
            for i in range(3):
                np.testing.assert_array_equal(a[i], reference[i](obs[i], t))
                # The middle episode ends early in this stream.
                if i != 1 or t < 5:
                    np.testing.assert_array_equal(a[i], actors[i](obs[i], t))
