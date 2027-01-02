"""End-to-end verification of the published original logs and derived files."""

import json
import unittest

from causes.contest import CONTROLS, SIZE, TARGETS
from causes.replay import points
from causes.score import selections
from stride.aftermath import analyze
from stride.bound import ceiling
from stride.contest import RESULTS
from stride.diagnostic import summarize
from stride.score import result, verify
from stride.selection import sensitivity


def read_rows(name):
    return list(map(json.loads, (RESULTS / (name + ".jsonl")).read_text().splitlines()))


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = verify()

    def test_paired_summary(self):
        summary = result(*self.data)
        self.assertEqual(summary, json.loads((RESULTS / "summary.json").read_text()))
        self.assertEqual(summary["selections"], SIZE * len(TARGETS))
        self.assertEqual(summary["first_four"]["all"]["n"], 4 * SIZE)
        self.assertEqual(summary["initial"]["n"], SIZE)
        for t in TARGETS:
            selected = summary["targets"][t]["all"]
            self.assertEqual(selected["n"], SIZE)
            self.assertLessEqual(summary["interventions"][t]["phase"], SIZE)
            for m in CONTROLS:
                test = summary["pairs"][t][m]
                self.assertAlmostEqual(
                    test["mean"], selected["mean"]["walker"] - selected["mean"][m]
                )
                self.assertTrue(test["low"] <= test["mean"] <= test["high"])

    def test_original_choices(self):
        log, paths, best, _ = self.data
        self.assertEqual(read_rows("selections"), list(selections(log, paths, best)))
        self.assertEqual(read_rows("failures"), list(points(log, best)))
        self.assertEqual(
            json.loads((RESULTS / "selection.json").read_text()), sensitivity(log, paths, best)
        )

    def test_measurements(self):
        log = self.data[0]
        out = summarize(log)
        self.assertEqual(json.loads((RESULTS / "diagnostic.json").read_text()), out)
        for t in ("104", "after100", "after250", "600", "999"):
            self.assertEqual(
                out["all"][t]["n"], sum(times[t]["n"] for k, times in out.items() if k != "all")
            )
        self.assertEqual(
            out["all"]["999"]["n"],
            sum(r["walker"]["steps"] == 1000 for c, r in log.items() if c.trial < 4),
        )

    def test_retrospective(self):
        self.assertEqual(ceiling(*self.data[:3]), json.loads((RESULTS / "bound.json").read_text()))
        post = analyze(*self.data, read_rows("posthoc"))
        self.assertEqual(post, json.loads((RESULTS / "posthoc.json").read_text()))
        self.assertEqual(post["failures"]["n"], len(read_rows("failures")))
