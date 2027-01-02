import json
import unittest

from pressure.score import load, summary
from pressure.study import RESULTS


class ReportTests(unittest.TestCase):
    def test_summary_and_regression(self):
        trials = load()
        self.assertEqual(summary(trials), json.loads((RESULTS / "summary.json").read_text()))
        baseline = RESULTS.parents[1] / "causes/results"
        self.assertEqual(
            (baseline / "nominal.csv").read_bytes(), (RESULTS / "nominal.csv").read_bytes()
        )
        known = [json.loads(s) for s in (RESULTS / "known.jsonl").read_text().splitlines()]
        reference = [json.loads(s) for s in (baseline / "known.jsonl").read_text().splitlines()]
        for row, old in zip(known, reference, strict=True):
            self.assertEqual(row["seed"], old["seed"])
            self.assertEqual(row["applied"], 0)
            for k in ("score", "steps"):
                self.assertEqual(row[k], old["rows"]["walker"][k])
