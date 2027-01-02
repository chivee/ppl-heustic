"""Independent identities for all recorded blind choices and subsequent analyses."""

import json
import unittest

from causes.contest import CONTROLS, SIZE, TARGETS
from causes.replay import points
from causes.score import selections
from crosscheck.analysis import summarize
from crosscheck.contest import RESULTS
from crosscheck.score import result, verify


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
        report = summarize(*self.data)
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

    def test_comparison(self):
        from crosscheck.compare import summarize as compare

        with (RESULTS / "matched.jsonl").open() as f:
            a = compare(*self.data, map(json.loads, f))
        self.assertEqual(a, json.loads((RESULTS / "compare.json").read_text()))
        m = a["fixed_paths"]["crosscheck"]
        self.assertAlmostEqual(m["mean"], self.report["pairs"]["median5"]["median5"]["mean"])
        self.assertEqual(m["ahead"], self.report["targets"]["median5"]["all"]["wins"]["median5"])

    def test_identity(self):
        log, _, _, extra = self.data
        for c, r in log.items():
            w = r["walker"]
            if w["events"] and w["opportunity"] == "drop":
                lags, timely = w["opening"]
                self.assertGreater((lags + 0.5) / (1 + lags + timely), 0.10)
                self.assertGreater(lags, 0)
            if w["trip"] >= 0 and w["contact"] is not None:
                self.assertEqual(w["projected"], w["choice"] == "hold" and w["contact"][3] > 0.35)
            if c not in extra:
                continue
            base = {key: v for key, v in w.items() if key not in ("observations", "applied")}
            if not w["projected"]:
                self.assertEqual(base, extra[c]["no_projection"])
            if w["trip"] < 0:
                self.assertEqual(base, extra[c]["no_refinement"])
            if w["events"]:
                self.assertEqual(base, extra[c]["no_value"])
