import json
import unittest
from dataclasses import replace

import numpy as np

from causes.contest import METHODS, SIZE, TARGETS, starts
from causes.score import objective
from stride.contest import ROOT, ablate, attack, check, trial
from stride.diagnostic import summarize
from stride.history import check as check_history
from stride.policy import Evidence, Stride
from stride.score import audit, regression
from stride.tracker import REF, Cycle, K, P, lerp
from stride.tracker import SIZE as PERIOD


class Control(unittest.TestCase):
    def test_reset_and_isolation(self):
        agent = Stride()
        single = [agent.start(), agent.start()]
        stream = np.random.default_rng(41).normal(0.0, 0.01, (383, 2, 17))
        stream[:, :, 0] += 1.21
        before = stream.copy()
        for t, pair in enumerate(stream):
            u = agent(pair, t)
            np.testing.assert_array_equal(u, [a(o, t) for a, o in zip(single, pair, strict=True)])
            self.assertTrue(np.all(np.abs(u) <= 1.0))
        np.testing.assert_array_equal(stream, before)
        a = single[0].__self__
        self.assertIsNotNone(a.engine)
        pdf = a.mass.pdf
        single[0](np.r_[1.25, np.zeros(16)], 0)
        self.assertIsNot(a.mass.pdf, pdf)
        self.assertEqual((a.engine, a.trip, a.blends, a.mixed, a.active), (None, -1, 0, 0, False))

    def test_circular_estimate(self):
        engine = Cycle()
        for t in (68, 0, 1, 2):
            engine.phase = engine.align(REF[t, :17])
            distance = (engine.phase - t + PERIOD / 2) % PERIOD - PERIOD / 2
            self.assertLess(abs(distance), 0.5)
        np.testing.assert_allclose(lerp(REF, 68.5), (REF[68] + REF[0]) / 2)
        np.testing.assert_array_equal(lerp(K, 69.0), K[0])

    def test_timing_evidence(self):
        v = Evidence()
        for x, y, z in [(0.1, 0, 0.1), (0.7, 0.71, 0.72), (0.7, 0.52, 0.45)]:
            v.observe(25, x, y, z, 0.004)
        self.assertEqual((v.early, v.late, v.lag_chance), (0, 0, 0.5))
        v.observe(26, 0.65, 0.8, 0.68, 0.004)
        self.assertEqual((v.early, v.late, v.lag_chance), (0, 1, 0.75))
        v.observe(27, 0.65, 0.65, 0.2, 0.004)
        self.assertEqual((v.early, v.late, v.lag_chance), (1, 1, 0.5))

    def test_blend(self):
        a = Stride()
        a._begin(np.r_[1.25, np.zeros(16)])
        a.noisy, a.t, a.noise = True, 20, 0.004
        a.mass.mean = 0.9
        v = a.mass.pdf
        v.mean, v.sd, v.n = 0.84, 0.1, 4
        a.compensate()
        self.assertEqual(a.blends, 0)
        v.sd = 0.015
        a.compensate()
        self.assertEqual((a.blends, a.corrections), (1, 1))
        self.assertAlmostEqual(a.scale, (0.9 * 0.55 + 0.84 * 0.45) ** 0.82)
        a.mass.mean = 1.1
        a.compensate()
        self.assertEqual((a.blends, a.corrections, a.conflicts), (2, 1, 1))
        self.assertAlmostEqual(a.scale, (1.1 * 0.2 + 0.84 * 0.8) ** 0.82)

    def test_closed_loop(self):
        c = replace(starts(41)[-1], trial=0, point=(0.31, 0.54, 0.83, 0.15, 0.51, 0.94))
        r = trial(c)
        audit(c, "walker", r["walker"], r)
        for arm, row in ablate(c).items():
            audit(c, arm, row, r)
        out = summarize({c: r})
        self.assertAlmostEqual(out["combined"]["after100"]["unit_mass"], 0.134)
        with self.assertRaises(ValueError):
            audit(c, "walker", r["walker"] | {"trip": 40}, r)


class Study(unittest.TestCase):
    def test_provenance(self):
        check()
        rows = regression()
        check_history(json.loads((ROOT / "results/history.json").read_text()))
        self.assertEqual([rows[k]["full"]["walker"] for k in ("six", "four", "nine")], [6, 4, 9])
        np.testing.assert_array_equal(P, np.load(ROOT / "development/centers.npy")[8])
        self.assertEqual(K.shape, (69, 6, 17))

    def test_attack_rebuild(self):
        def fake(cases):
            for c in cases:
                yield {
                    m: {"score": 1000 * c.point[j % len(c.point)], "steps": 1000}
                    for j, m in enumerate(METHODS)
                }

        log, paths, best = attack(411, fake)
        self.assertEqual(len({c.seed for c in log}), SIZE)
        self.assertTrue(
            all(11_500_000_000 <= c.seed < 12_000_000_000 and c.panel == "stride" for c in log)
        )
        for t in TARGETS:
            for i, path in enumerate(paths[t]):
                pick = best[t][i]
                self.assertEqual(path[:4], paths["break"][i][:4])
                self.assertEqual(list(range(8)), [c.trial for c in path])
                self.assertEqual({pick.seed}, {c.seed for c in path})
                self.assertEqual(pick, max(path, key=lambda c: objective(log[c], t)))


class Guard(unittest.TestCase):
    def test_published_development(self):
        from stride.development.guard import analyze
        from stride.score import verify

        root = ROOT / "results"

        def records(name):
            return map(json.loads, (root / name).read_text().splitlines())

        report = analyze(*verify(), records("guard.jsonl"), records("posthoc.jsonl"))
        self.assertEqual(report, json.loads((root / "guard.json").read_text()))
        self.assertEqual((root / "guard.csv").read_bytes(), (root / "nominal.csv").read_bytes())

    def test_gate_before_phase(self):
        from stride.development.guard import LoadGuard

        act = LoadGuard().start()
        agent = act.__self__
        o = np.r_[1.25, np.zeros(16)]
        act(o, 0)
        agent.mass.pdf.mean = 1.11
        from unittest.mock import patch

        with patch.object(Stride, "_response"):
            agent._response(o, 249)
            self.assertTrue(agent.track_phase)
            agent._response(o, 250)
            self.assertFalse(agent.track_phase)
            agent.mass.pdf.mean = 0.95
            agent._response(o, 251)
            self.assertFalse(agent.track_phase)
        act(o, 0)
        self.assertTrue(agent.track_phase)
        self.assertIsNone(agent.decision)
