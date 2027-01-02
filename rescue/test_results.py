"""End-to-end verification of the published original logs and derived files."""

import json
import unittest

from causes.contest import CONTROLS, SIZE, TARGETS
from causes.replay import points
from causes.score import selections
from rescue.aftermath import summarize as aftermath
from rescue.contest import RESULTS
from rescue.diagnostic import summarize
from rescue.score import result, verify
from rescue.selection import sensitivity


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
            self.assertEqual(sum(item["n"] for item in summary["interventions"][t].values()), SIZE)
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
        out = summarize(self.data)
        self.assertEqual(json.loads((RESULTS / "diagnostic.json").read_text()), out)
        for k, total in [("first_four", 4 * SIZE), ("median_target", SIZE)]:
            self.assertEqual(sum(out[k][m]["n"] for m in ("none", "pulse", "mass")), total)
            self.assertEqual(out["risk_" + k]["n"], total)

    def test_post_reveal_analysis(self):
        out = aftermath(*self.data, read_rows("posthoc"))
        self.assertEqual(out, json.loads((RESULTS / "posthoc.json").read_text()))
        self.assertEqual(out["abstention"]["8"]["all_wins"], out["median_target"]["walker"]["wins"])
