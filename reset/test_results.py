import json
import unittest

from joint.score import verify as previous
from reset.study import RESULTS, N, summary, verify


class Audit(unittest.TestCase):
    def test_summary(self):
        log, picks = verify()
        self.assertEqual(len(log), N * 8)
        self.assertTrue(
            all(c.family == "combined" and 9_500_000_000 <= c.seed < 10_000_000_000 for c in picks)
        )
        report = summary(log, picks)
        self.assertEqual(report, json.loads((RESULTS / "summary.json").read_text()))
        for c, r in zip(picks, report["selection"], strict=True):
            self.assertEqual(r["line"], r["path"][c.trial])
            self.assertEqual(len(r["path"]), 8)
        for name in ("nominal.csv", "known.jsonl"):
            self.assertEqual(
                (RESULTS / name).read_bytes(),
                (RESULTS.parents[1] / "joint/results" / name).read_bytes(),
            )
        _, prior = previous()
        dev = list(map(json.loads, (RESULTS / "development.jsonl").read_text().splitlines()))
        for r, c in zip(dev, prior, strict=True):
            self.assertEqual((r["seed"], r["family"]), (c.seed, c.family))
            self.assertLess(r["seed"], 9_500_000_000)
