import json
import unittest
from unittest.mock import patch

import numpy as np

from causes.contest import METHODS, SIZE, TARGETS
from causes.score import objective
from rescue.contest import ROOT, ablate, attack, check, trial
from rescue.development.density import examples
from rescue.development.search import export
from rescue.development.snapshots import crossings
from rescue.development.streams import capture, cases
from rescue.policy import DENSITY, PULSE, Parallel, Rescue, fold_probability
from rescue.score import audit, regression


def obs():
    o = np.zeros(17)
    o[0] = 1.25
    return o


class Control(unittest.TestCase):
    def test_reset_isolation_and_commands(self):
        agent = Rescue()
        single = [agent.start(), agent.start()]
        stream = np.random.default_rng(41).normal(0, 0.01, (150, 2, 17))
        stream[:, :, 0] += 1.21
        before = stream.copy()
        for t, pair in enumerate(stream):
            u = agent(pair, t)
            np.testing.assert_array_equal(u, [a(o, t) for a, o in zip(single, pair, strict=True)])
            self.assertTrue(np.all(abs(u) <= 1))
        np.testing.assert_array_equal(stream, before)
        a = single[0].__self__
        old = a.mass.pdf
        single[0](obs(), 0)
        self.assertIsNot(old, a.mass.pdf)
        self.assertEqual((a.start_pulse, a.blends, a.reductions, a.active), (-1, 0, 0, False))

    def test_precision_and_blending(self):
        mass = Parallel()
        mass.observe(25, 1.0, 0.90, 0.90, 0.08)
        self.assertEqual((mass.n, mass.pdf.n), (1, 0))
        a = Rescue()
        a._begin(obs())
        a.noisy, a.t, a.noise = True, 20, 0.004
        a.mass.mean = 0.9
        v = a.mass.pdf
        v.mean, v.sd, v.n = 0.84, 0.1, 4
        a.compensate()
        self.assertEqual(a.blends, 0)
        v.sd = 0.015
        a.compensate()
        self.assertEqual((a.blends, a.grip_adjustments), (1, 1))
        self.assertAlmostEqual(a.scale, (0.9 * 0.55 + 0.84 * 0.45) ** 0.82)
        a.use_grip = False
        a.compensate()
        self.assertAlmostEqual(a.scale, 0.87**0.82)
        a._begin(obs())
        a.noisy = True
        a.mass.mean = 0.9
        a.mass.pdf.sd = 0.015
        a.compensate()
        self.assertEqual(a.reductions, 1)
        self.assertAlmostEqual(a.scale, (1 + 0.9**0.82) * 0.5)

    def test_recovery_duration(self):
        # The delayed command history must contain the actual pulse.
        a = Rescue().start().__self__
        a._act_one(obs(), 0)
        a.start_pulse = 1
        a.rear = 3
        for t in range(1, 16):
            before = a.command.copy()
            with patch("rescue.policy.Point._act_one", return_value=np.zeros(6)):
                got = a._act_one(obs(), t)
            if t <= sum(PULSE["frames"]):
                k = int(t > PULSE["frames"][0])
                want = np.clip(np.roll(PULSE["bias"][k], 3), -1, 1)
                np.testing.assert_array_equal(got, want)
                np.testing.assert_array_equal(a.command, got)
            else:
                np.testing.assert_array_equal(got, np.zeros(6))
                np.testing.assert_array_equal(a.command, before)

    def test_training_matches_observable_features(self):
        pair = list(cases())[1]
        r = capture(pair)
        cut = DENSITY["crossing"]
        rows = list(examples(r, cut))
        self.assertGreater(len(rows), 0)
        for (x, _, _), (t, y) in zip(rows, sorted(crossings(r)), strict=True):
            np.testing.assert_array_equal(x, y)
            a = Rescue()
            a._begin(obs())
            a.t = t
            a.previous_pose = r[t - 1, 10:16]
            a.position = np.r_[r[t, 2:4], r[t, 10:16]]
            frame = np.r_[r[t, 22:24], np.zeros(6), r[t, 4:7], r[t, 24:30]]
            a._alert(frame, a.position[2:])
            self.assertAlmostEqual(a.peak, fold_probability(x))
        r[:, :2] = np.nan
        for (x, b, s), (y, c, d) in zip(rows, examples(r, cut), strict=True):
            np.testing.assert_array_equal(x, y)
            self.assertEqual((b, s), (c, d))

    def test_controlled_replay(self):
        case, reference = list(cases())[6]
        r = trial(case)
        self.assertEqual(r["median5"], reference)
        audit("walker", r["walker"], r)
        for arm, row in ablate(case).items():
            audit(arm, row, r)
        with self.assertRaises(ValueError):
            audit("walker", r["walker"] | {"first": -1}, r)


class Study(unittest.TestCase):
    def test_provenance(self):
        check()
        rows = regression()
        self.assertEqual([rows[k]["full"]["walker"] for k in ("six", "four")], [6, 4])
        lines = (ROOT / "development/trace.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 82)
        self.assertEqual(export(json.loads(lines[-1])["center"]), PULSE)

    def test_attack_rebuild(self):
        def fake(cases):
            for c in cases:
                yield {
                    m: {"score": 1000 * c.point[j % len(c.point)], "steps": 1000}
                    for j, m in enumerate(METHODS)
                }

        log, paths, best = attack(411, fake)
        self.assertEqual(len({c.seed for c in log}), SIZE)
        self.assertTrue(all(10**10 <= c.seed < 10_500_000_000 and c.panel == "rescue" for c in log))
        for t in TARGETS:
            for i, path in enumerate(paths[t]):
                pick = best[t][i]
                self.assertEqual(path[:4], paths["break"][i][:4])
                self.assertEqual(list(range(8)), [c.trial for c in path])
                self.assertEqual({pick.seed}, {c.seed for c in path})
                self.assertEqual(pick, max(path, key=lambda c: objective(log[c], t)))
