"""Check the old development comparisons separately from the new attack."""

import json
import unittest

from glide.study import RESULTS, ROOT, report, verify


class Study(unittest.TestCase):
    def test_original_data(self):
        log, best = verify()
        self.assertEqual(json.loads((RESULTS / "summary.json").read_text()), report(log, best))
        self.assertTrue(all(10_500_000_000 <= c.seed < 11_000_000_000 for c in best))
        self.assertEqual(len({c.seed for c in best}), 32)
        self.assertEqual(len(log), 256)
        self.assertTrue(all(c.panel == "glide" and c.family == "surface" for c in log))

    def test_development_uses_only_old_proposals(self):
        r = ROOT.parent
        ref = {}
        with (r / "causes/results/search.jsonl").open() as f:
            for line in f:
                item = json.loads(line)
                c = item["case"]
                if c["trial"] < 4:
                    ref[c["seed"], c["trial"]] = (c["family"], item["rows"]["median5"]["steps"])
        groups = {}
        with (r / "rescue/development/transfer.jsonl").open() as f:
            for line in f:
                x = json.loads(line)
                key = (x["family"], x["start"], x["gradual"], x["maximum"])
                point = x["seed"], x["proposal"]
                family, steps = ref[point]
                self.assertEqual(family, x["family"])
                if x["first"] == -1:
                    self.assertEqual((x["steps"], x["delta"]), (steps, 0.0))
                else:
                    self.assertGreaterEqual(x["first"], x["start"])
                groups.setdefault(key, set()).add(point)
        self.assertEqual(len(groups), 12)
        for key, group in groups.items():
            self.assertEqual(group, {c for c, v in ref.items() if v[0] == key[0]})

    def test_regression(self):
        r = ROOT.parent / "rescue/results"
        self.assertEqual((r / "nominal.csv").read_bytes(), (RESULTS / "nominal.csv").read_bytes())
        known = [json.loads(s) for s in (RESULTS / "known.jsonl").read_text().splitlines()]
        previous = [json.loads(s) for s in (r / "known.jsonl").read_text().splitlines()]
        self.assertEqual([s["seed"] for s in known], [s["seed"] for s in previous])
