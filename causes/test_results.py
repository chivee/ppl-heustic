"""Audit the published data independently of the simulator."""

import json
import unittest

from causes import diagnostic, explain, replay, score
from causes.contest import CONTROLS, SIZE, TARGETS
from causes.run import RESULTS


def lines(name):
    return [json.loads(line) for line in (RESULTS / name).read_text().splitlines()]


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = score.verify()

    def test_search_summary(self):
        summary = score.result(*self.data)
        self.assertEqual(summary, json.loads((RESULTS / "summary.json").read_text()))
        selected = lines("selections.jsonl")
        self.assertEqual(selected, list(score.selections(*self.data[:3])))
        self.assertEqual(len(selected), SIZE * len(TARGETS))
        self.assertEqual(len({r["chosen"] for r in selected}), summary["unique"])
        for t in TARGETS:
            group = [r for r in selected if r["target"] == t]
            self.assertEqual(len({r["seed"] for r in group}), SIZE)
            for m in CONTROLS:
                delta = (
                    sum(r["rows"]["walker"]["score"] - r["rows"][m]["score"] for r in group) / SIZE
                )
                self.assertAlmostEqual(delta, summary["pairs"][t][m]["mean"])

    def test_attribution(self):
        log, _, best, extra = self.data
        self.assertEqual(
            diagnostic.result(log, extra), json.loads((RESULTS / "diagnostic.json").read_text())
        )
        self.assertEqual(
            explain.breakdown(log, best), json.loads((RESULTS / "decomposition.json").read_text())
        )
        failures = lines("failures.jsonl")
        self.assertEqual(list(replay.points(log, best)), failures)
        self.assertEqual(
            [r["line"] for r in failures],
            json.loads((RESULTS / "summary.json").read_text())["failures"],
        )
        for x, y in zip(failures, lines("diagnoses.jsonl"), strict=True):
            for k in ("line", "seed", "family"):
                self.assertEqual(x[k], y[k])
            self.assertTrue(set(score.DIAGNOSTIC) <= y["rows"].keys())
