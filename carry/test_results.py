import json
import unittest

from carry import score
from carry.study import FAMILIES, RESULTS, N


class Audit(unittest.TestCase):
    def test_rebuild(self):
        data, picks = score.verify()
        summary = score.summary(data, picks)
        self.assertEqual(summary, json.loads((RESULTS / "summary.json").read_text()))
        self.assertEqual(len(data), N * len(FAMILIES) * 8)
        self.assertEqual(len(picks), N * len(FAMILIES))
        self.assertTrue(all(8500000000 <= c.seed < 9000000000 for c in picks))
        for c in picks:

            def gap(p):
                return data[p]["median5"]["score"] - data[p]["smooth"]["score"]

            self.assertEqual(gap(c), max(gap(p) for p in data if p.seed == c.seed))
        for filename in ["known.jsonl", "nominal.csv"]:
            self.assertEqual(
                (RESULTS / filename).read_bytes(),
                (RESULTS.parents[1] / "pressure/results" / filename).read_bytes(),
            )
        known = {
            r["spec"]["seed"]: r
            for r in map(
                json.loads,
                (RESULTS.parents[1] / "pressure/results/trials.jsonl").read_text().splitlines(),
            )
        }
        for line in (RESULTS / "development.jsonl").read_text().splitlines():
            row = json.loads(line)
            ref = known[row["seed"]]
            self.assertEqual(ref["spec"]["family"], row["family"])
            for field in ("steps", "score"):
                self.assertEqual(row["rows"]["Always"][field], ref["rows"]["always"][field])
