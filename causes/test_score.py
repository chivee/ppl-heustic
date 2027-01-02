import unittest
from dataclasses import replace

import numpy as np

from causes.contest import METHODS, SIZE, TARGETS, rank, starts, tournament
from causes.score import broken, check_measurements, objective, paired, selections


def fake(c):
    y = sum(c.point)
    return {m: {"steps": 1000, "score": 4000.0 + (k + 1) * y} for k, m in enumerate(METHODS)}


class ScoreTests(unittest.TestCase):
    def test_objectives_and_witness_boundaries(self):
        rows = fake(replace(starts(117)[0], point=(0.1,)))
        rows["walker"]["steps"] = 499
        rows["raw"]["steps"] = 700
        rows["threshold"]["steps"] = 700
        rows["median5"] = {"steps": 900, "score": 4000.0}
        self.assertTrue(broken(rows))
        for t in TARGETS:
            self.assertEqual(objective(rows, t), rank(rows, t))
        rows["median5"]["score"] = 3999.9
        self.assertFalse(broken(rows))
        rows["median5"]["score"] = 6000.0
        rows["walker"]["steps"] = 500
        self.assertFalse(broken(rows))

    def test_pairing_and_search_log(self):
        log, paths, best = tournament(341, lambda cases: map(fake, cases))
        picks = list(selections(log, paths, best))
        self.assertEqual(len(picks), len(TARGETS) * SIZE)
        for row in picks:
            self.assertIn(row["chosen"], row["search_lines"])
        for entry in log.values():
            for m, gap in zip(METHODS, [30, 5, -2, 0], strict=True):
                entry[m]["score"] = 5000.0 - gap
        for stats in paired(log, best).values():
            for m, delta in zip(METHODS[:-1], [30, 5, -2], strict=True):
                for k in ("mean", "high", "low"):
                    self.assertAlmostEqual(stats[m][k], delta)
                self.assertEqual(stats[m]["pass"], delta > 0)

    def test_censoring(self):
        c = starts(444)[0]
        r = {
            "steps": 104,
            "score": 30.0,
            "relaxed": 1,
            "measurements": {"100": [1.0, 0.04, 1.0, 1.0, 0.005]},
        }
        check_measurements(c, r)
        r["measurements"]["104"] = r["measurements"]["100"]
        with self.assertRaises(ValueError):
            check_measurements(c, r)
        r["steps"] = 105
        check_measurements(c, r)
        r["measurements"]["100"][1] = np.nan
        with self.assertRaises(ValueError):
            check_measurements(c, r)
