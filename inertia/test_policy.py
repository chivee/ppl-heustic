import unittest
import numpy as np

from direct.policy import Walker
from inertia.policy import Adaptive
from inertia.posterior import Mass, airborne, foot_impulse, joint


class EstimationTests(unittest.TestCase):
    def test_likelihood_distinguishes_latency_and_load(self):
        mass = Mass()
        for t in range(1, 14):
            mass.observe(t, .7, .7*.85, -.4, .008)
        self.assertAlmostEqual(mass.mean, .85, delta=.005)
        self.assertLess(mass.sd, .01)
        for t in range(40, 55):
            mass.observe(t, .7, -.4, .7*1.14, .008)
        self.assertAlmostEqual(mass.mean, 1.14, delta=.005)
        self.assertAlmostEqual(mass.weight.sum(), 1.)
        self.assertTrue(np.all(mass.weight >= 0.))
        old = mass.weight.copy()
        mass.observe(55, 0., 1., 1., .01)
        np.testing.assert_array_equal(old, mass.weight)

    def test_reject_contact_and_clipping(self):
        o = np.zeros(17)
        self.assertIsNone(airborne(o, 2))
        o[0] = 1.25
        frame = airborne(o, 2)
        self.assertAlmostEqual(foot_impulse(frame, frame), .31667*.008*9.81)
        o[13] = 10.
        self.assertIsNone(airborne(o, 2))
        self.assertAlmostEqual(joint(1., 2.), .0112)

    def test_independent_episode_state_and_reset(self):
        o = np.zeros(17)
        o[0] = 1.25
        a, b = Adaptive().start(), Adaptive().start()
        expected = Walker().start()(o, 0)
        np.testing.assert_array_equal(a(o, 0), expected)
        np.testing.assert_array_equal(b(o, 0), expected)
        a.__self__.mass.observe(1, .6, .5, .5, .008)
        self.assertEqual(b.__self__.mass.n, 0)
        np.testing.assert_array_equal(a(o, 0), expected)
        self.assertEqual(a.__self__.mass.n, 0)
        self.assertEqual(a.__self__.scale, 1.)
        self.assertFalse(a.__self__.active)

    def test_unbatched_matches_envpool_batch(self):
        agent = Adaptive()
        separate = [agent.start(), agent.start()]
        stream = np.random.default_rng(7).normal(0, .03, (40, 2, 17))
        stream[:, :, 0] += 1.24
        before = stream.copy()
        for t, obs in enumerate(stream):
            u = agent(obs, t)
            np.testing.assert_array_equal(u, [a(o, t) for a, o in zip(separate, obs)])
            self.assertTrue(np.all(abs(u) <= 1.))
        np.testing.assert_array_equal(before, stream)
