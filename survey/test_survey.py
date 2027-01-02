"""Small local regression checks. No network, external code or physics engine needed."""

import csv
import gzip
import itertools
import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from survey import analyze
from survey.heur.dispatch import Policy


class SurveyTests(unittest.TestCase):
    def test_inputs_disjoint(self):
        used = set(range(33000, 33180))
        for start, count, _ in json.loads((analyze.HERE / "seeds.json").read_text()).values():
            block = set(range(start, start + count))
            self.assertFalse(block & used)
            used.update(block)

    def test_bonferroni(self):
        self.assertAlmostEqual(2 * (1 - analyze.NormalDist().cdf(analyze.Z)) * 24, 0.05)

    def test_duplicate_or_missing_stream_is_rejected(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "invalid.csv.gz"
            for body in ["", "0,1,Global,0,0,0\n" * 2]:
                with gzip.open(path, "wt") as fp:
                    fp.write("problem,seed,method,regret,reward,resets\n" + body)
                with self.assertRaises(AssertionError):
                    list(analyze.bandit_rows(path, 1, 2))

    def test_known_setup_dp_against_enumeration(self):
        jobs = [
            (9, 14, 3, 1, 0, 0),
            (6, 12, 4, 1, 0, 1),
            (8, 8, 3, 2, 0, 2),
            (5, 27, 1, 0, 0, 3),
            (7, 26, 2, 0, 0, 4),
            (5, 14, 5, 2, 0, 5),
        ]
        p = Policy()
        p.multiple = True
        p.known = {(0, 1): 6, (0, 2): 3, (1, 2): 7, (1, 0): 5, (2, 1): 8, (2, 0): 11}

        def cost(order):
            total = 0
            t = 6
            prev = 0
            for i in order:
                length, due, weight, family, _, _ = jobs[i]
                t += length + p.known.get((prev, family), 0)
                total += weight * max(0, t - due)
                prev = family
            return total

        got = list(reversed(p.solve(jobs, 6, 0)))
        self.assertEqual(sorted(got), list(range(6)))
        self.assertEqual(cost(got), min(map(cost, itertools.permutations(range(6)))))

    def test_saved_tables(self):
        for name, generate in [
            ("heur", analyze.heur),
            ("walker", analyze.walker),
            ("dispatch", analyze.dispatch),
            ("bandit", analyze.bandits),
        ]:
            table = StringIO()
            csv.writer(table, lineterminator="\n").writerows(
                [round(v, 8) if isinstance(v, float) else v for v in row] for row in generate()
            )
            self.assertEqual(table.getvalue(), (analyze.OUT / f"{name}_table.csv").read_text())


if __name__ == "__main__":
    unittest.main()
