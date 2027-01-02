import json
import unittest

from carry.score import verify as previous
from joint import score, windows
from joint.study import FAMILIES, RESULTS, N


class Audit(unittest.TestCase):
    def test_results_and_diagnostics(self):
        log, picks = score.verify()
        summary = score.summary(log, picks)
        self.assertEqual(summary, json.loads((RESULTS / "summary.json").read_text()))
        self.assertEqual(len(log), 8 * N * len(FAMILIES))
        _, old = previous()
        self.assertFalse({c.seed for c in old} & {c.seed for c in picks})
        for filename in ("known.jsonl", "nominal.csv"):
            self.assertEqual(
                (RESULTS / filename).read_bytes(),
                (RESULTS.parents[1] / "carry/results" / filename).read_bytes(),
            )
        pilots = list(map(json.loads, (RESULTS / "development.jsonl").read_text().splitlines()))
        self.assertEqual(
            [(r["family"], r["seed"]) for r in pilots], [(c.family, c.seed) for c in old]
        )
        w = json.loads((RESULTS / "windows.json").read_text())
        self.assertEqual(w, windows.report(w["entries"]))
        combined = [c for c in picks if c.family == "combined"]
        for c, r in zip(combined, w["entries"], strict=True):
            self.assertEqual(c.seed, r["seed"])
            self.assertEqual(r["start"], 120 + int(200 * c.point[0]) + int(150 * c.point[4]) - 75)
            spans = list(r["windows"].values())
            self.assertLessEqual(sum(v["frames"] for v in spans), log[c]["joint"]["uses"])
            for v, length in zip(spans, [40, 10, 150, 10, 40], strict=True):
                self.assertTrue(0 <= v["frames"] <= length)
                self.assertTrue(0 <= v["sums"][0] <= v["frames"])
                self.assertTrue(all(x >= 0 for x in v["sums"]))

    def test_post_disclosure_interventions(self):
        log, picks = score.verify()
        data = list(map(json.loads, (RESULTS / "ablation.jsonl").read_text().splitlines()))
        for c, r in zip(picks, data, strict=True):
            self.assertEqual((c.seed, c.family), (r["seed"], r["family"]))
            self.assertEqual(set(r["rows"]), {"height", "pitch", "limited"})
            for row in r["rows"].values():
                score.outcome({k: row[k] for k in ("score", "steps")})
                self.assertTrue(0 <= row["uses"] <= max(0, row["steps"] - 80))
                if not log[c]["joint"]["uses"]:
                    self.assertEqual(row, log[c]["joint"])
