"""Audit the secondary experiment independently of the original point selection."""

import json
import unittest

from causes.contest import DELAY, FAMILIES
from reflex.study import RESULTS, SIZE, N, attack, report, verify


class Study(unittest.TestCase):
    def test_zero_gap(self):
        row = {"no_mass": {"score": 1.0}, "median5": {"score": 1.0}}
        log, paths, best = attack(41, lambda jobs: [row] * len(jobs))
        self.assertEqual(len(log), SIZE * 8)
        self.assertTrue(all(c.trial == 0 for c in best))
        for i, path in enumerate(paths):
            self.assertEqual({c.seed for c in path}, {best[i].seed})
            self.assertEqual({c.family for c in path}, {FAMILIES[i // N]})
            for c in path:
                self.assertEqual(len(c.point), 3 if c.family in DELAY else 6)
                self.assertTrue(all(0 <= v <= 1 for v in c.point))

    def test_original_logs(self):
        data = verify()
        log, _paths, best, _ = data
        stats = report(*data)
        self.assertEqual(stats, json.loads((RESULTS / "summary.json").read_text()))
        self.assertEqual(len(log), 768)
        self.assertEqual(len(best), 96)
        self.assertTrue(all(11_000_000_000 <= c.seed < 11_500_000_000 for c in best))
        for key in ("first_four", "selected"):
            r = stats[key]
            self.assertEqual(
                r["wins"] + r["ties"] + r["losses"], SIZE * (4 if key == "first_four" else 1)
            )
            self.assertAlmostEqual(r["gap"], r["mean"]["no_mass"] - r["mean"]["median5"])
        self.assertLessEqual(stats["selected"]["wins"], SIZE - stats["any_tie"])

    def test_nominal_and_triggers(self):
        base = RESULTS.parents[1] / "rescue/results"
        self.assertEqual(
            (RESULTS / "nominal.csv").read_bytes(), (base / "nominal.csv").read_bytes()
        )
        with (base / "measure_known.jsonl").open() as old, (RESULTS / "known.jsonl").open() as new:
            for a, b in zip(map(json.loads, old), map(json.loads, new), strict=True):
                self.assertEqual(
                    (a["seed"], a["pulse"], a["peak"]), (b["seed"], b["alert"], b["peak"])
                )
                if a["pulse"] < 0:
                    self.assertEqual((a["steps"], a["score"]), (b["steps"], b["score"]))
