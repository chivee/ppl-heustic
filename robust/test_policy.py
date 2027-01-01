import unittest
import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d
from robust.policy import CompensatedWalker


class PolicyTest(unittest.TestCase):
    def test_storage_and_episode_isolation(self):
        rng = np.random.default_rng(23)
        stream = rng.normal(0, .05, (60, 2, 17))
        stream[:, :, 0] += 1.25
        before = stream.copy()
        p = CompensatedWalker()
        actors = [p.start(), p.start()]
        for i, obs in enumerate(stream):
            result = p(obs, i)
            for j, act in enumerate(actors):
                np.testing.assert_array_equal(act(obs[j], i), result[j])
        np.testing.assert_array_equal(stream, before)
        np.testing.assert_array_equal(p(stream[0], 0), CompensatedWalker()(stream[0], 0))

    def test_control_is_unmodified_until_disturbed(self):
        o = np.zeros(17)
        o[0] = 1.25
        act = CompensatedWalker().start()
        for t in range(2):
            if t:
                o[11] = 5.
            np.testing.assert_array_equal(act(o, t), Walker2d()(o[None], t)[0])
        self.assertFalse(act.__self__.disturbed)

    def test_detect_missing_initial_response_and_bias(self):
        o = np.zeros(17)
        o[0] = 1.25
        p = CompensatedWalker().start()
        p(o, 0)
        p(o, 1)
        self.assertTrue(p.__self__.missed_start)
        p = CompensatedWalker().start()
        biased = o.copy()
        biased[0] += .06
        biased[1] += .04
        p(biased, 0)
        self.assertTrue(p.__self__.disturbed)
        self.assertEqual(p.__self__.z, 1.25)
        self.assertEqual(p.__self__.pitch_offset, .04)
        p(o, 0)
        self.assertEqual(p.__self__.pitch_offset, 0.)
        self.assertFalse(p.__self__.disturbed)

    def test_lead_expires_and_resets(self):
        a = CompensatedWalker().start()
        state = a.__self__
        o = np.zeros(17)
        o[0] = 1.28
        a(o, 0)
        o[12] = 3.
        state.lag = .5
        a(o, 1)
        self.assertEqual(state.lead_until, 61)
        for t in range(2, 62):
            state.lag = .15
            a(o, t)
        self.assertEqual(state.lead_until, 61)
        a(o, 0)
        self.assertEqual(state.lead_until, 0)

    def test_response_alignment(self):
        o = np.zeros(17)
        o[0] = 1.25
        agents = [CompensatedWalker().start() for _ in range(2)]
        for a, direction in zip(agents, [1, -1]):
            a(o, 0)
            x = o.copy()
            x[12] = 3.
            a(x, 1)
            x[11:] += direction*a.__self__.change
            a(x, 2)
        self.assertLess(agents[0].__self__.lag, agents[1].__self__.lag)
