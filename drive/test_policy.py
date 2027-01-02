"""Inference, matched interventions, delayed branching and reproducibility."""

import json
import unittest

import numpy as np

from drive.contest import STRATA, N, cases, tape, trial
from drive.mass import GRID, PRIOR, WIDTH, features, posterior
from drive.policy import Drive, choose
from drive.replay import replay
from drive.score import arm, validate


class Tests(unittest.TestCase):
    def test_likelihood(self):
        for z in [0.87, 0.95, 1.01]:
            pdf = PRIOR * np.exp(-0.5 * ((GRID - z) / 0.023) ** 2)
            mean, p = posterior(z, 0.023)
            self.assertAlmostEqual(mean, (pdf @ GRID) / pdf.sum())
            self.assertAlmostEqual(p, 1 - pdf[-1] / pdf.sum())
        self.assertEqual(choose(0.75), "safe")
        self.assertEqual(choose(0.75001), "fast")

    def test_selective_memory(self):
        rng = np.random.default_rng(585)
        x = rng.normal(size=(160, 19))
        u = rng.normal(size=(WIDTH, 6))
        f = features(x, u)
        x[:-WIDTH] = 0.0
        np.testing.assert_array_equal(f, features(x, u))
        self.assertEqual(f.size, 78)

    def test_design(self):
        jobs = list(cases(2156))
        n = 2 * len(STRATA) * N
        self.assertEqual(len(jobs), 2 * n)
        self.assertEqual(len({c["seed"] for c in jobs}), n)
        for a, b in zip(jobs[::2], jobs[1::2], strict=True):
            self.assertEqual(a, {**b, "mass": 1.0})
            self.assertLess(b["mass"], 0.95)
            self.assertLess(a["onset"], 405)
        for j in range(0, len(jobs), 2 * N):
            np.testing.assert_array_equal(tape(jobs[j])[0], tape(jobs[j + 1])[0])

    def test_reset(self):
        act = Drive().start()
        o = np.r_[1.25, np.zeros(16)]
        act(o, 0)
        a = act.__self__
        a.commands[:] = 1
        a.selected = "fast"
        act(o, 0)
        self.assertIsNone(a.selected)
        self.assertFalse(a.commands.any())

    def test_fork(self):
        jobs = list(cases(2156))
        for c in jobs[:2]:
            r = json.loads(json.dumps(trial(c)))
            validate(r, c)
            self.assertIsNotNone(r["estimates"])
            for name in ("recent", "cadence", "impulse"):
                self.assertTrue(replay((name, r)))
            self.assertEqual(arm(r, "recent"), r["selected"])
            wrong = {**r, "selected": "invalid"}
            with self.assertRaises((AssertionError, ValueError)):
                validate(wrong, c)


if __name__ == "__main__":
    unittest.main()
