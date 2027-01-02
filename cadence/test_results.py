"""Independent identities for all recorded blind choices and subsequent analyses."""

import json
import unittest

from cadence.analysis import summarize
from cadence.contest import RESULTS
from cadence.score import result, verify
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
        self.assertEqual(self.report["selections"], 2 * SIZE * len(TARGETS))

    def test_pairs(self):
        self.assertEqual(self.report, json.loads((RESULTS / "summary.json").read_text()))
        n = 0
        for target in TARGETS:
            r = self.report["targets"][target]["all"]
            self.assertEqual(r["n"], 2 * SIZE)
            for arm in CONTROLS:
                d = self.report["pairs"][target][arm]
                self.assertAlmostEqual(d["mean"], r["mean"]["walker"] - r["mean"][arm])
                self.assertLessEqual(d["low"], d["mean"])
                self.assertLessEqual(d["mean"], d["high"])
                n += int(d["low"] > 0 and d["mean"] > 0)
        self.assertEqual(n, self.report["passed"])
        self.assertEqual(self.report["interval_success"], n == 18)
        means = [v["mean"] for g in self.report["pairs"].values() for v in g.values()]
        self.assertEqual(self.report["mean_success"], all(v > 0 for v in means))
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
        from cadence.compare import summarize as compare

        with (RESULTS / "matched.jsonl").open() as f:
            a = compare(*self.data, map(json.loads, f))
        self.assertEqual(a, json.loads((RESULTS / "compare.json").read_text()))
        m = a["fixed_paths"]["cadence"]
        for t in TARGETS:
            self.assertEqual(m[t]["repicked"], 0)
            for k in CONTROLS:
                self.assertAlmostEqual(m[t][k], self.report["pairs"][t][k]["mean"])

    def test_identity(self):
        log, _, _, extra = self.data
        for c, r in log.items():
            w = r["walker"]
            if w["fit"]:
                self.assertIsNone(w["support"])
            if w["trip"] < 0 and not w["events"]:
                self.assertEqual(w["score"], r["median5"]["score"])
                self.assertEqual(w["steps"], r["median5"]["steps"])
            if c not in extra:
                continue
            prev = extra[c]["original"]
            if w["events"] or w["trip"] >= 0 or w["timing"] is None:
                self.assertEqual(w["score"], prev["score"])
            elif w["opportunity"] == "drop":
                self.assertTrue(prev["events"])
                self.assertLess(w["timing"][1], 0.9)
            else:
                self.assertEqual(prev["trip"], 210)
            if w["fit"]:
                self.assertEqual(extra[c]["no_step"]["score"], r["median5"]["score"])

    def test_panels(self):
        log, paths, best, _ = self.data
        self.assertEqual(len({c.seed for c in log}), 2 * SIZE)
        for t in TARGETS:
            for k in CONTROLS:
                means = [p[t]["mean"]["walker"] - p[t]["mean"][k] for p in self.report["panels"]]
                self.assertAlmostEqual(sum(means) / 2, self.report["pairs"][t][k]["mean"])
            self.assertEqual(len(set(best[t])), 2 * SIZE)
            self.assertEqual(len(paths[t]), 2 * SIZE)

    def test_mixture(self):
        from cadence.mixture import bounds, html, margins, mix

        data = margins(self.report)
        record = json.loads((RESULTS / "mixture.json").read_text())
        self.assertEqual(html(data) + "\n", (RESULTS / "mixture.html").read_text())
        limits = bounds(data)
        self.assertEqual(limits["cuts"], record["cuts"])
        for t, row in zip(TARGETS, mix(data, 0.25), strict=True):
            for k, x in zip(CONTROLS, row, strict=True):
                self.assertAlmostEqual(x, self.report["pairs"][t][k]["mean"])
                self.assertEqual(x, record["differences"][t][k])
        for w in (j / 1000 for j in range(1001)):
            self.assertEqual(
                all(x > 0 for r in mix(data, w) for x in r), limits["lower"] < w < limits["upper"]
            )

    def test_matched_decisions(self):
        from cadence.decisions import SINGLE
        from cadence.decisions import summarize as control

        log, _, best, extra = self.data
        with (RESULTS / "decisions.jsonl").open() as f:
            results = control(log, best, extra, map(json.loads, f))
        self.assertEqual(results, json.loads((RESULTS / "decisions.json").read_text()))
        for k in SINGLE:
            self.assertAlmostEqual(
                results["initial"]["effects"][k]["mean"],
                self.report["effects"]["walker minus " + k]["mean"],
            )
        for name, cs in (("initial", list(extra)), ("selected", best["median5"])):
            net = sum(
                log[c]["walker"]["score"] - log[c]["median5"]["score"]
                for c in cs
                if log[c]["walker"]["trip"] >= 0
            )
            self.assertAlmostEqual(net / len(cs), results[name]["effects"]["stay_median5"]["mean"])

    def test_removals(self):
        from causes.contest import disturbance

        log, _, _, _ = self.data
        rows = json.loads((RESULTS / "removals.json").read_text())
        self.assertEqual([r["line"] for r in rows], self.report["failures"])
        cases = list(log)
        for r in rows:
            c = cases[r["line"] - 1]
            self.assertEqual((c.seed, c.family), (r["seed"], r["family"]))
            a = log[c]["walker"]
            self.assertEqual(a["steps"], r["observed_steps"])
            self.assertEqual(a["score"], log[c]["median5"]["score"])
            noise, delay, physics, event = disturbance(c)
            self.assertIsNone(event)
            self.assertEqual(physics, r["physics"])
            self.assertEqual(int(delay[: a["steps"]].sum()), r["delays_before_end"])
            modes = {"default_" + k for k in physics}
            if delay.any():
                modes.add("no_delay")
            if noise.any():
                modes.update(("clean_all", "clean_height", "clean_pitch"))
            self.assertEqual(set(r["controls"]), modes)
            for q in r["controls"].values():
                self.assertTrue(0 < q["steps"] <= 1000)
