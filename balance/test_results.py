"""Independent identities for all recorded blind choices and subsequent analyses."""

import json
import unittest

from balance.analysis import attribution
from balance.contest import RESULTS
from balance.score import result, verify
from causes.contest import CONTROLS, SIZE, TARGETS
from causes.replay import points
from causes.score import selections


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = verify()
        cls.report = result(*cls.data)

    def test_selections(self):
        log, paths, best, _ = self.data
        for name, generator in (
            ("selections", selections(log, paths, best)),
            ("failures", points(log, best)),
        ):
            with (RESULTS / f"{name}.jsonl").open() as f:
                self.assertEqual(list(generator), list(map(json.loads, f)))
        self.assertEqual(self.report["unique"], len({c for group in best.values() for c in group}))
        self.assertEqual(self.report["selections"], SIZE * len(TARGETS))

    def test_pairs(self):
        self.assertEqual(self.report, json.loads((RESULTS / "summary.json").read_text()))
        n = 0
        for target in TARGETS:
            r = self.report["targets"][target]["all"]
            self.assertEqual(r["n"], SIZE)
            for arm in CONTROLS:
                d = self.report["pairs"][target][arm]
                self.assertAlmostEqual(d["mean"], r["mean"]["walker"] - r["mean"][arm])
                self.assertLessEqual(d["low"], d["mean"])
                self.assertLessEqual(d["mean"], d["high"])
                n += int(d["low"] > 0 and d["mean"] > 0)
        self.assertEqual(n, self.report["passed"])
        self.assertEqual(self.report["success"], n == 18)

    def test_attribution(self):
        report = attribution(*self.data)
        self.assertEqual(report, json.loads((RESULTS / "analysis.json").read_text()))
        for name, branches in report["actions"].items():
            r = self.report["first_four" if name == "first_four" else "targets"]
            g = (r if name == "first_four" else r[name])["all"]
            self.assertEqual(sum(b["n"] for b in branches.values()), g["n"])
            self.assertAlmostEqual(
                sum(b["net"] for b in branches.values()) / g["n"],
                g["mean"]["walker"] - g["mean"]["median5"],
            )
            for key, a in branches.items():
                self.assertEqual(a["wins"] + a["ties"] + a["losses"], a["n"])
                self.assertEqual(
                    a["rescued"] + a["lost_finish"] + a["both_full"] + a["both_short"], a["n"]
                )
                if key in ("untouched", "declined"):
                    self.assertEqual(a["ties"], a["n"])
        for k in CONTROLS:
            v = report["budget"][k]
            self.assertEqual(len(v), 8)
            self.assertAlmostEqual(v[-1]["delta"], self.report["pairs"][k][k]["mean"])
        self.assertEqual(
            report["sensors"]["all"]["999"]["n"], self.report["first_four"]["all"]["full"]["walker"]
        )

    def test_veto(self):
        from balance.veto import summarize

        with (RESULTS / "veto_replay.jsonl").open() as f:
            outcome = summarize(*self.data[:3], map(json.loads, f))
        self.assertEqual(outcome, json.loads((RESULTS / "veto.json").read_text()))
        for k in TARGETS:
            for m in CONTROLS:
                self.assertAlmostEqual(
                    outcome["0"][k]["means"][m], self.report["pairs"][k][m]["mean"]
                )

    def test_forecast(self):
        from balance.forecast import evaluate, tasks

        log, _, best, _ = self.data
        with (RESULTS / "forecasts.jsonl").open() as f:
            stats = evaluate(list(tasks(log, best)), map(json.loads, f))
        self.assertEqual(stats, json.loads((RESULTS / "forecast.json").read_text()))
        for group in ("first_four", "median5"):
            r = self.report["interventions"][group]
            for kind in ("early", "near"):
                self.assertEqual(r[kind], stats[group][kind]["n"])

    def test_options(self):
        from balance.options import analyze

        with (RESULTS / "alternatives.jsonl").open() as f:
            opt = analyze(*self.data, map(json.loads, f))
        self.assertEqual(opt, json.loads((RESULTS / "options.json").read_text()))
        self.assertEqual(opt["points"], SIZE * 8)
        self.assertEqual(opt["extra_episodes"], 2 * opt["decisions"])
        self.assertAlmostEqual(
            opt["worst_minus_median"]["observed"]["mean"],
            self.report["pairs"]["median5"]["median5"]["mean"],
        )
        for k in ("first_minus_median", "fixed_picks_minus_median", "worst_minus_median"):
            scores = opt[k]
            for choice in ("observed", "stay", "shorter", "faster", "pitch_only", "true_grip"):
                self.assertLessEqual(scores[choice]["mean"], scores["best_action"]["mean"])
            self.assertGreaterEqual(scores["best_with_median"]["mean"], 0.0)

    def test_example(self):
        import csv

        with (RESULTS / "example.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1001)
        self.assertTrue(all(r["median"] == r["balance"] for r in rows[:299]))
        self.assertLess(float(rows[536]["balance_height"]), 0.8)
        self.assertGreater(float(rows[478]["balance"]), float(rows[478]["median"]))
        log = self.data[0]
        case = list(log)[199]
        self.assertEqual(case.seed, 13551105382)
        self.assertEqual(float(rows[536]["balance"]), log[case]["walker"]["score"])
        self.assertEqual(float(rows[1000]["median"]), log[case]["median5"]["score"])
