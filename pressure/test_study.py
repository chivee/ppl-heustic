import unittest
from collections import Counter

import numpy as np

from pressure.model import Always, Impact, Release
from pressure.study import GROUPS, N, design, tape


class PressureTests(unittest.TestCase):
    def test_balanced_protocol(self):
        samples = list(design(599))
        self.assertEqual(Counter(s["family"] for s in samples), {f: N for f in GROUPS})
        self.assertEqual(len(samples), len({s["seed"] for s in samples}))
        self.assertTrue(all(8_000_000_000 <= s["seed"] < 8_500_000_000 for s in samples))
        for f in ("combined", "surface"):
            self.assertEqual(
                sum(s["family"] == f and s["friction_scale"] < 1 for s in samples), N // 2
            )
        r = samples[-1]
        self.assertLess(r["mass_scale"], 1)
        tape_diff = tape(r) - tape(r | {"bias": 0.0})
        self.assertEqual(np.count_nonzero(tape_diff), 320)
        np.testing.assert_array_equal(tape_diff[:, 2:], 0)

    def test_surface_order_and_missing_contact(self):
        a, b, c = Impact(), Impact(), Impact()
        x = np.zeros(17)
        for t in range(420):
            for model, z in ((a, 1.203), (b, 1.108), (c, 1.43)):
                x[0] = z
                model.update(x, t)
        self.assertLess(a.mean, 1.0)
        self.assertGreater(b.mean, 1.0)
        self.assertEqual(c.mean, 1.0)
        self.assertFalse(c.ready)

    def test_no_leak_to_normal(self):
        state = np.zeros(17)
        state[0] = 1.25
        for cls in [Release, Always]:
            run = cls().start()
            run(state, 0)
            self.assertFalse(run.__self__.free)
            self.assertEqual(run.__self__.applied, 0)
            self.assertTrue(np.all(np.isfinite(run(state, 1))))


class StatisticalTests(unittest.TestCase):
    def test_paired_signs(self):
        from pressure.score import summary

        data = []
        for spec in design(8881):
            scores = {
                k: {"score": v, "steps": 1000}
                for k, v in zip(
                    ("walker", "impact", "always", "raw", "threshold", "median5"),
                    (6000, 6100, 6200, 5400, 5800, 6100),
                    strict=True,
                )
            }
            scores["impact"]["applied"] = scores["always"]["applied"] = 410
            v = spec["friction_scale"]
            scores["walker"]["estimates"] = {
                t: [v - 0.09, v - 0.03] for t in ("100", "250", "400", "last")
            }
            data.append({"spec": spec, "rows": scores})
        report = summary(data)
        self.assertAlmostEqual(report["comparisons"]["friction_mae"]["mean"], 0.06)
        self.assertAlmostEqual(report["comparisons"]["walker"]["low"], 100.0)
        self.assertAlmostEqual(report["comparisons"]["always"]["high"], -100.0)
        self.assertFalse(report["comparisons"]["median5"]["pass"])
        self.assertEqual(report["total"]["ties"]["median5"], 6 * N)
