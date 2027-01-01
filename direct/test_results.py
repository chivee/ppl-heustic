"""Cross-check the published results and the two post-hoc diagnostics without MuJoCo."""
import csv
import json
from itertools import product
import unittest

import numpy as np

from direct.attack import merit, tape
from direct.score import RESULTS, result, verify
from direct.symmetric import compare


class PublishedResults(unittest.TestCase):
    def test_primary(self):
        summary, selected = result()
        self.assertEqual(json.loads(json.dumps(summary)),
                         json.loads((RESULTS / "scores.json").read_text()))
        with (RESULTS / "selected.jsonl").open() as f:
            for case, line in zip(selected, f, strict=True):
                self.assertEqual(json.loads(json.dumps(case)), json.loads(line))

    def test_previous_target(self):
        path = RESULTS / "symmetric.jsonl"
        summary = compare(path)
        self.assertEqual(summary, json.loads((RESULTS / "symmetric.json").read_text()))

        # Check the old target independently of the adaptive tournament code.
        groups = {}
        with path.open() as f:
            for line in f:
                record = json.loads(line)
                case = record["case"]
                self.assertEqual(case["target"], "v041")
                group = groups.setdefault(case["seed"], [])
                if "rows" in record:
                    r = record["rows"]
                    self.assertEqual(case["trial"], len(group))
                    old = r["v041"]
                    other = [r["raw"], r["threshold"]]
                    broken = old["steps"] < 500 and any(
                        m["steps"] >= 900 and m["score"] >= 4000 for m in other)
                    gap = max(m["score"] for m in other) - old["score"]
                    group.append(((broken, gap), case))
                else:
                    self.assertEqual(len(group), 8)
                    self.assertEqual(case, max(group, key=lambda pair: pair[0])[1])
        self.assertEqual(len(groups), 216)

    def test_physics_ablations(self):
        log, picks, _, _ = verify()
        with (RESULTS / "traction.csv").open() as f:
            rows = csv.DictReader(f)
            for c in picks:
                if c.family != "traction":
                    continue
                physics = tape(c)[2]
                for m, friction, obs in product((1, 0), repeat=3):
                    row = next(rows)
                    self.assertEqual((int(row["seed"]), int(row["trial"])), (c.seed, c.trial))
                    self.assertEqual(bool(int(row["original_break"])), merit(log[c])[0])
                    self.assertEqual(float(row["mass_scale"]), physics["mass_scale"] if m else 1.)
                    self.assertEqual(float(row["friction_scale"]),
                                     physics["friction_scale"] if friction else 1.)
                    self.assertEqual(int(row["observations_perturbed"]), obs)
                    score, steps = float(row["return"]), int(row["steps"])
                    self.assertTrue(np.isfinite(score) and 1 <= steps <= 1000)
                    if m and friction and obs:
                        self.assertEqual(log[c]["direct"], dict(score=score, steps=steps))
            self.assertIsNone(next(rows, None))


if __name__ == "__main__":
    unittest.main()
