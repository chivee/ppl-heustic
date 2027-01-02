"""Independent identities for all recorded blind choices and subsequent analyses."""

import json
import unittest

from causes.contest import CONTROLS, SIZE, TARGETS
from causes.replay import points
from causes.score import selections
from outlook.analysis import attribution
from outlook.contest import RESULTS
from outlook.score import result, verify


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
        means = [v["mean"] for g in self.report["pairs"].values() for v in g.values()]
        self.assertEqual(self.report["means_ahead"], sum(x > 0 for x in means))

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

    def test_alternatives(self):
        from outlook.alternatives import summarize

        with (RESULTS / "alternatives.jsonl").open() as f:
            a = summarize(*self.data, map(json.loads, f))
        self.assertEqual(a, json.loads((RESULTS / "alternatives.json").read_text()))
        for t in TARGETS:
            self.assertEqual(a["fixed_paths"]["never"][t]["median5"], 0.0)
            for m in CONTROLS:
                self.assertAlmostEqual(
                    a["fixed_paths"]["walker"][t][m], self.report["pairs"][t][m]["mean"]
                )

    def test_recovery_decisions(self):
        from outlook.policy import VALUES

        log, _, _, extra = self.data
        for c, r in log.items():
            a = r["walker"]
            k = a["opportunity"]
            if k:
                self.assertEqual(
                    bool(a["events"]), VALUES[k]["utility"] > 0 and VALUES[k]["n"] >= 3
                )
            if a["choice"] == "faster":
                self.assertLessEqual(max(a["contact"][1], a["contact"][3]), 0.35)
            if c in extra:
                if a["events"]:
                    self.assertEqual(
                        extra[c]["no_value"], {k: v for k, v in a.items() if k != "observations"}
                    )
                if a["trip"] >= 0:
                    self.assertEqual(
                        extra[c]["no_stability"],
                        {k: v for k, v in a.items() if k != "observations"},
                    )
