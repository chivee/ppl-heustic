import unittest

import numpy as np

from sole.history import run
from sole.model import WIDTH, features, load, posterior
from sole.policy import Sole
from sole.score import audit, tests
from sole.study import cases, tape, trial
from stride.regression import known


class Study(unittest.TestCase):
    def test_factorial(self):
        group = list(cases(365))[:8]
        self.assertEqual([r["code"] for r in group], list(range(8)))
        self.assertEqual(len({r["seed"] for r in group}), 1)
        a = tape(group[0])[0]
        for i, c in enumerate(group):
            x, lag, _, event = tape(c)
            self.assertFalse(lag.any())
            self.assertEqual(bool(event), bool(i & 3))
            self.assertEqual(c["mass"] < 1, bool(i & 1))
            self.assertEqual(c["friction"] < 1, bool(i & 2))
            self.assertEqual(bool(c["bias"]), bool(i & 4))
            np.testing.assert_array_equal(x[:, 2:], a[:, 2:])
            np.testing.assert_array_equal(x[:285], a[:285])
            self.assertAlmostEqual(x[405, 1] - a[405, 1], c["bias"])

    def test_flat_features_and_reset(self):
        p = features(np.zeros((WIDTH, 19)))
        self.assertEqual(p.shape, (113,))
        v, w = posterior(p, load())
        self.assertTrue(np.isfinite(v))
        self.assertAlmostEqual(w.sum(), 1.0)
        act = Sole().start()
        x = np.r_[1.25, np.zeros(16)]
        act(x, 0)
        storage = act.__self__.window
        act(x, 0)
        self.assertIsNot(storage, act.__self__.window)

    def test_old_timing(self):
        c = list(known())[8]
        row, a = run(c, "adaptive")
        self.assertEqual((row["steps"], a.choice), (1000, "stay"))
        self.assertLess(a.trip, 300)

    def test_paired(self):
        case = list(cases(78))[7] | {"seed": 421498}
        r = trial(case)
        audit(r)
        from stride.contest import run_candidate

        orig = run_candidate(case["seed"], tape(case))
        self.assertEqual(r["rows"]["stay"], {k: orig[k] for k in ("steps", "score")})
        altered = r | {"choice": "other"}
        with self.assertRaises(ValueError):
            audit(altered)
        vals = tests([r] * 256)
        for d in vals.values():
            self.assertAlmostEqual(d["low"], d["high"])
