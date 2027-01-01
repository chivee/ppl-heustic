import unittest

import numpy as np

from blind.score import paired, summarize, METHODS


class ScoreTest(unittest.TestCase):
    def test_clusters_stay_paired(self):
        # Each cluster contains very different scores, but the same mean in its
        # stratum. Resampling seeds independently would widen these intervals.
        rows = []
        for shift in (-10, 30):
            for group in range(6):
                for d in (-100, 0, 100):
                    rows.append({m: dict(score=group + (d+shift if m == "release" else 0),
                                         steps=1000) for m in METHODS})
        stats = paired(rows, np.random.default_rng(53), 6, 3)
        for r in stats.values():
            self.assertEqual((r["delta"], r["lo"], r["hi"], r["se"]), (10, 10, 10, 0))

    def test_counts_include_short_runs_and_ties(self):
        rows = [{m: dict(score=0 if m == "release" else val, steps=t) for m in METHODS}
                for val, t in ((0, 1000), (100, 270), (-8, 1))]
        r = summarize(rows)["methods"]["raw"]
        self.assertEqual((r["wins_vs_release"], r["losses_vs_release"], r["ties"]), (1, 1, 1))
        self.assertEqual(r["full_length"], 1)
        self.assertAlmostEqual(r["mean"], 92/3)
