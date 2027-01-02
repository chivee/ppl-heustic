import unittest
from unittest.mock import patch

import numpy as np

from balance import safety
from balance.contest import attack
from balance.development.density import extract, ll
from balance.policy import Balance
from balance.score import regression
from causes.contest import METHODS, SIZE


class PolicyTest(unittest.TestCase):
    def test_likelihood(self):
        rng = np.random.default_rng(589)
        y = rng.normal(size=(20, 19))
        y[:, -1] = np.square(y[:, -1])
        x = extract(y)
        for i in range(3, len(y)):
            v, _ = safety.inputs(y[i, :17], y[i - 3, :17], *y[i, -2:])
            np.testing.assert_array_equal(v, x[i])
        for name, model in [("det.npz", safety.NEAR), ("anticipate.npz", safety.EARLY)]:
            with np.load(safety.ROOT / name) as m:
                expected = ll(x, m)
            np.testing.assert_allclose([model(a) for a in x], expected, atol=1.0e-10)

    def test_program(self):
        base = np.zeros(6)
        self.assertEqual(safety.PROGRAM.shape, (16, 24))
        for x in safety.PROGRAM:
            n = int(x[:3].sum())
            for i in range(n):
                y = safety.command(x, i, False, base)
                np.testing.assert_array_equal(np.roll(y, 3), safety.command(x, i, True, base))
                self.assertTrue((abs(y) <= 1).all())
            self.assertIs(safety.command(x, n, True, base), base)

    def test_episodes(self):
        factory = Balance()
        a, b = factory.start(), factory.start()
        x = np.r_[1.25, np.zeros(16)]
        for i in (a, b):
            i(x, 0)
        lft, rgt = a.__self__, b.__self__
        lft.active = True
        with patch.object(lft.guard, "trigger", return_value=(6, 20.0)) as trigger:
            for t in range(1, 110):
                a(x, t)
            self.assertEqual(trigger.call_count, 1)
        self.assertFalse(rgt.guard.events)
        a(x, 0)
        self.assertFalse(lft.guard.events)

    def test_attack(self):
        def ties(batch):
            return [{m: {"steps": 1000, "score": 5000.0} for m in METHODS} for _ in batch]

        log, paths, best = attack(9125, ties)
        self.assertEqual(len(log), 8 * SIZE)
        self.assertEqual(len({c.seed for c in log}), SIZE)
        for name, group in paths.items():
            for path, c in zip(group, best[name], strict=True):
                self.assertEqual(c, path[0])
                self.assertEqual(len({v.seed for v in path}), 1)
                self.assertTrue(13_500_000_000 <= c.seed < 14_000_000_000)

    def test_regression(self):
        result = regression()
        self.assertEqual([result[k]["full"] for k in ("six", "four", "nine")], [6, 4, 9])
