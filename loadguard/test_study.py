import json
from unittest import TestCase

from loadguard.study import METHODS, RESULTS, audit, report, search, verify


class Direct(TestCase):
    def test_chosen_proposals(self):
        def synthetic(jobs):
            for c in jobs:
                yield {m: {"score": c.point[j % 6], "steps": 1000} for j, m in enumerate(METHODS)}

        log, selected = search(46, synthetic)
        self.assertEqual(len({c.seed for c in log}), 32)
        self.assertTrue(
            all(c.family == "traction" and 13_000_000_000 <= c.seed < 13_500_000_000 for c in log)
        )
        for c in selected:
            group = [p for p in log if p.seed == c.seed]
            self.assertEqual([p.trial for p in group], list(range(8)))
            self.assertEqual(
                c, max(group, key=lambda p: log[p]["median5"]["score"] - log[p]["guard"]["score"])
            )

    def test_gate(self):
        rows = {m: {"score": 2.0, "steps": 500} for m in METHODS}
        rows["never"]["score"] = 3.0
        rows["guard"]["mass"] = [1.05, 0.015, 1.18]
        rows["short_gate"] = rows["never"].copy()
        audit(rows)
        rows["guard"]["mass"][0] = 1.051
        with self.assertRaises(ValueError):
            audit(rows)
        rows["guard"]["score"] = 3.0
        audit(rows)
        rows["guard"]["steps"] = 249
        with self.assertRaises(ValueError):
            audit(rows)

    def test_results(self):
        log, chosen = verify()
        result = report(log, chosen)
        self.assertEqual(json.loads((RESULTS / "summary.json").read_text()), result)
        self.assertEqual(len(result["lines"]), 32)
        self.assertEqual(result["first_four"]["n"], 128)
        self.assertEqual(result["selected"]["n"], 32)
        for name, v in result["comparisons"].items():
            means = result["selected"]["mean"]
            self.assertAlmostEqual(v["mean"], means["guard"] - means[name])
            self.assertLessEqual(v["low"], v["mean"])
            self.assertGreaterEqual(v["high"], v["mean"])

    def test_exploratory_bounds(self):
        from loadguard.explain import explain

        log, selected = verify()
        d = explain(log, selected)
        self.assertEqual(d, json.loads((RESULTS / "diagnostic.json").read_text()))
        self.assertLessEqual(d["reranked"]["best_minus_median"], d["selected"]["best_minus_median"])
        rows = json.loads((RESULTS / "early.json").read_text())
        self.assertEqual(
            [r["line"] for r in rows],
            [i for i, r in enumerate(log.values(), 1) if r["guard"]["mass"] is None],
        )
        for r in rows:
            c = list(log)[r["line"] - 1]
            self.assertEqual(r["seed"], c.seed)
            self.assertEqual(r["median5"], log[c]["median5"])
            for k in ("score", "steps"):
                self.assertEqual(r["stride"][k], log[c]["stride"][k])
