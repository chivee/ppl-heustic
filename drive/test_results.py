"""Consistency checks against the sealed design and the untouched rollouts."""

import json
import unittest
from hashlib import sha256

import numpy as np

from drive.contest import RESULTS, ROOT, STRATA, N
from drive.controls import report
from drive.explore import html
from drive.replay import jobs
from drive.score import arm, failures, read, regression
from drive.value import diagnostic, outcome


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read()
        cls.summary = json.loads((RESULTS / "summary.json").read_text())
        cls.extra = json.loads((RESULTS / "value.json").read_text())

    def test_files(self):
        for line in (ROOT / "results.sha256").read_text().splitlines():
            digest, path = line.split()
            self.assertEqual(sha256((ROOT.parent / path).read_bytes()).hexdigest(), digest)
        self.assertEqual(len(self.rows), 4 * N * len(STRATA))
        self.assertEqual(self.summary["regression"], regression())
        self.assertEqual((RESULTS / "explore.html").read_text(), html(self.rows) + "\n")
        count = sum(1 for _ in jobs(self.rows))
        self.assertEqual((RESULTS / "replay.txt").read_text().strip(), f"{count} matched")

    def test_same_prefix(self):
        for r in self.rows:
            if r["selected"] is None:
                self.assertEqual(len({v["score"] for v in r["scores"].values()}), 1)
            else:
                self.assertEqual(arm(r, "recent"), r["selected"])
                for v in r["scores"].values():
                    self.assertGreaterEqual(v["steps"], r["prefix"]["steps"])

    def test_estimators(self):
        d = self.summary["pooled"]
        reached = [r for r in self.rows if r["estimates"]]
        self.assertEqual(len(reached), d["eligible"])
        for k, v in d["estimation"].items():
            m = np.array([r["case"]["mass"] for r in reached])
            mu, p = np.array([r["estimates"][k] for r in reached]).T
            self.assertAlmostEqual(v["mae"], abs(m - mu).mean())
            self.assertAlmostEqual(v["brier"], ((p - (m < 0.96)) ** 2).mean())

    def test_controller_selection(self):
        table = self.summary["pooled"]["control"]
        actual = [outcome(r, "recent") for r in self.rows]
        for name, stats in table.items():
            scores = np.array([outcome(r, name) for r in self.rows])
            self.assertAlmostEqual(scores.mean(), stats["return"])
            self.assertAlmostEqual((actual - scores).mean(), stats["gap"])
            if name in ("impulse", "short", "hybrid"):
                d = self.extra["vs"][name]
                self.assertAlmostEqual(d["gain"], stats["gap"])
                self.assertAlmostEqual(
                    sum(c["total"] for c in d["cells"].values()) / len(self.rows), d["gain"]
                )
        self.assertEqual(
            list(failures(self.rows)),
            list(map(json.loads, (RESULTS / "failures.jsonl").read_text().splitlines())),
        )

    def test_sensitivity(self):
        self.assertEqual(self.extra, json.loads(json.dumps(diagnostic(self.rows), allow_nan=False)))
        panel = self.summary["pooled"]
        path = self.extra["mix_weight_brier_fast_return"]
        for row, name in [(path[0], "impulse"), (path[-1], "recent")]:
            self.assertAlmostEqual(panel["estimation"][name]["brier"], row[1])
            self.assertEqual(panel["control"][name]["fast"], row[2])
            self.assertAlmostEqual(panel["control"][name]["return"], row[3])

    def test_full_controls(self):
        controls = list(map(json.loads, (RESULTS / "controls.jsonl").read_text().splitlines()))
        ref = json.loads((RESULTS / "controls.json").read_text())
        self.assertEqual(report(self.rows, controls), ref)
        self.assertEqual(
            ref["pooled"]["recent"]["return"], self.summary["pooled"]["control"]["recent"]["return"]
        )

    def test_independent_panels(self):
        from drive.confirm import CUTS, PRIMARY, choices, schedule, verify

        data = list(map(json.loads, (RESULTS / "confirm.jsonl").read_text().splitlines()))
        key = verify(RESULTS / "confirm-seed.txt")
        self.assertEqual([r["case"] for r in data], list(schedule(key)))
        self.assertEqual(len(data), 2048)
        seeds = {r["case"]["seed"] for r in data}
        self.assertEqual(len(seeds), 1024)
        self.assertFalse(seeds.intersection({r["case"]["seed"] for r in self.rows}))
        result = json.loads((RESULTS / "confirm.json").read_text())
        self.assertEqual(result["cuts"], CUTS)
        decisions = [choices(r["estimates"]) for r in data]
        for name in ("recent", *PRIMARY):
            actual = [
                r["scores"][a[name] or "unchanged"][0] for a, r in zip(decisions, data, strict=True)
            ]
            self.assertAlmostEqual(np.mean(actual), result["pooled"]["control"][name]["mean"])

    def test_thresholds(self):
        from drive.calibration import equivalent
        from drive.confirm import CUTS

        estimate = json.loads((RESULTS / "calibration.json").read_text())
        self.assertEqual(CUTS, {k: v["cut"] for k, v in estimate["retuned"].items()})
        bound = equivalent()
        for r in self.rows:
            if r["estimates"]:
                self.assertEqual(r["reading"] < bound, r["selected"] == "fast")
