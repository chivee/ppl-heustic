"""The supplementary reports have separate seed pools and estimation protocols."""

import json
import unittest

import numpy as np

from estimator import score as median
from evidence import score
from evidence.guarded import GatedMass
from inertia.posterior import Mass


class FinalTests(unittest.TestCase):
    def test_results_and_seed_separation(self):
        first = median.load()
        second = score.load()
        self.assertFalse({r["spec"]["seed"] for r in first} & {r["spec"]["seed"] for r in second})
        for module, rows in [(median, first), (score, second)]:
            self.assertEqual(
                module.result(rows), json.loads((module.DATA / "summary.json").read_text())
            )

    def test_guard_requires_sensor_evidence(self):
        plain = Mass()
        guarded = GatedMass()
        for estimator in (plain, guarded):
            estimator.observe(40, 0.8, 0.74, 0.72, 0.012)
        np.testing.assert_array_equal(guarded.weight, plain.weight)
        guarded.accelerated = True
        for estimator in (plain, guarded):
            estimator.observe(48, 0.8, 0.75, 0.70, 0.012)
        self.assertGreater(np.max(np.abs(guarded.weight - plain.weight)), 1.0e-5)
        self.assertFalse(GatedMass().accelerated)

    def test_post_reveal_regressions(self):
        folder = score.DATA
        self.assertEqual(
            (folder / "nominal.csv").read_bytes(),
            (folder.parents[1] / "inertia/results/nominal.csv").read_bytes(),
        )
        quick = json.loads((folder / "regression.json").read_text())
        self.assertEqual(quick["matches"], 255)
        self.assertEqual([r["seed"] for r in quick["mismatches"]], [60040128])
        rows = [json.loads(s) for s in (folder / "guarded.jsonl").read_text().splitlines()]
        known = quick["known"]
        self.assertEqual(len(known), 10)
        for r, ref in zip(rows[:10], known, strict=True):
            self.assertEqual((r["seed"], r["group"]), (ref["seed"], ref["origin"]))
            expected = ref["adaptive" if r["first"] is None else "quick"]
            self.assertEqual((r["steps"], r["score"]), (expected["steps"], expected["score"]))
        self.assertEqual([r["steps"] for r in rows[:6]], [708] + [1000] * 5)
        for r, trial in zip(rows[10:], score.load(), strict=True):
            spec = trial["spec"]
            self.assertEqual((r["seed"], r["group"]), (spec["seed"], spec["family"]))
            self.assertEqual(r["first"] is None, r["group"] == "switch_clean")
            self.assertTrue(1 <= r["steps"] <= 1000 and np.isfinite(r["score"]))
            if r["first"] is not None:
                self.assertTrue(0 <= r["first"] < r["steps"])
            if r["first"] is None or r["first"] <= 25:
                expected = trial["rows"]["adaptive" if r["first"] is None else "quick"]
                self.assertEqual((r["steps"], r["score"]), (expected["steps"], expected["score"]))
        self.assertEqual(sum(r["steps"] == 1000 for r in rows[10:]), 401)
        self.assertEqual(round(np.mean([r["score"] for r in rows[10:]])), 6343)
