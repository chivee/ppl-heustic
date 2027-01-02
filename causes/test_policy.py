import unittest

import numpy as np

from causes.observer import Ground, Load, Tilt, contact, momentum
from causes.policy import Walker


def reset():
    x = np.zeros(17)
    x[0] = 1.25
    return x


class PolicyTests(unittest.TestCase):
    def test_speed_changes_and_ground_evidence(self):
        x = reset()
        x[0] = 1.21
        a, b = Ground(), Ground()
        for i in range(105):
            x[8] = 0.29
            a.observe(x, i)
            x[8] = 0.91
            b.observe(x, i)
        self.assertGreater(a.mean, 1.10)
        self.assertLess(b.mean, 0.90)
        np.testing.assert_allclose(contact(x), [0.0, 0.91], atol=1e-12)
        np.testing.assert_allclose(momentum(x), [0.91, 0.0])
        for i in range(32):
            x[8] = 0.91
            x[9] = 0.0
            b.observe(x, 105 + 2 * i)
            x[8] = 0.05
            x[9] = 1.0
            b.observe(x, 106 + 2 * i)
        self.assertGreater(b.running, 1.0)

    def test_tilt_jump_and_other_channel_burst(self):
        a, b = reset(), reset()
        b[1] = 0.075
        t = Tilt()
        t.observe(a, b, 20, 0.00002)
        self.assertGreater(t.bias, 0.070)
        t.observe(b, a, 23, 0.00002)
        self.assertEqual(t.bias, 0.0)
        b[2] += 0.09
        t.observe(a, b, 45, 0.00002)
        self.assertEqual(t.bias, 0.0)
        b[2], b[10] = 0.0, 10.0
        t.observe(a, b, 60, 0.00002)
        self.assertEqual(t.bias, 0.0)

    def test_contaminated_impulses(self):
        sensor = Load()
        sensor.dirty = True
        sensor.observe(21, 0.7, 0.57, -0.7, 0.008)
        self.assertEqual(sensor.n, 0)
        sensor.dirty = False
        for i in range(10):
            sensor.observe(i + 30, 0.7, 0.57, -0.7, 0.008)
        self.assertAlmostEqual(sensor.mean, 0.57 / 0.7, delta=0.01)
        weights = sensor.weight.copy()
        sensor.observe(90, 0.7, 0.75, 0.72, 0.06)
        np.testing.assert_array_equal(weights, sensor.weight)

    def test_batch_isolation_and_reset(self):
        agent = Walker()
        single = [agent.start(), agent.start()]
        stream = np.random.default_rng(41).normal(0.0, 0.01, (150, 2, 17))
        stream[:, :, 0] += 1.21
        before = stream.copy()
        for t, obs in enumerate(stream):
            u = agent(obs, t)
            np.testing.assert_array_equal(u, [a(o, t) for a, o in zip(single, obs)])
            self.assertTrue(np.all(abs(u) <= 1.0))
        np.testing.assert_array_equal(stream, before)
        old = single[0].__self__.grip
        single[0](reset(), 0)
        self.assertIsNot(old, single[0].__self__.grip)
        self.assertEqual(single[0].__self__.load, 1.0)
        self.assertFalse(single[0].__self__.active)
