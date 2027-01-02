import unittest
from collections import Counter

from causes.contest import (
    EXTRA,
    METHODS,
    SIZE,
    TARGETS,
    disturbance,
    starts,
    tournament,
)


def rows(score):
    return {m: {"steps": 1000, "score": score} for m in METHODS}


class AttackTests(unittest.TestCase):
    def test_same_seed_independent_objectives(self):
        def evaluate(cases):
            for c in cases:
                r = rows(5000.0)
                r["median5"]["score"] += c.point[0]
                r["raw"]["score"] -= c.point[0]
                yield r

        log, paths, picks = tournament(281, evaluate)
        self.assertEqual(len({c.seed for c in log}), SIZE)
        self.assertTrue(all(c.seed >= 7_500_000_000 for c in log))
        self.assertNotEqual(paths["raw"][0][4:], paths["median5"][0][4:])
        for lane in range(SIZE):
            for target in TARGETS:
                chain = paths[target][lane]
                self.assertEqual([c.trial for c in chain], list(range(8)))
                self.assertEqual(len({c.seed for c in chain}), 1)
                self.assertEqual(paths["raw"][lane][:4], chain[:4])
                self.assertIn(picks[target][lane], chain)
                self.assertTrue(all(0 <= x <= 1 for c in chain for x in c.point))
            self.assertEqual(
                picks["median5"][lane], max(paths["median5"][lane], key=lambda c: c.point[0])
            )

    def test_switch_construction(self):
        cases = starts(143)
        self.assertEqual(set(Counter(c.family for c in cases).values()), {24})
        from dataclasses import replace

        groups = [
            disturbance(replace(c, point=(0.5,) * 6)) for c in cases[::24] if c.family in EXTRA
        ]
        self.assertEqual(groups[0][3]["friction_scale"], 1.0)
        self.assertEqual(groups[1][3]["mass_scale"], 1.0)
        self.assertLess(groups[2][3]["mass_scale"], 1.0)
        self.assertNotEqual(groups[2][3]["friction_scale"], 1.0)
        for noise, delays, physics, spec in groups:
            self.assertEqual(noise.shape, (1000, 17))
            self.assertFalse(delays.any())
            self.assertFalse(physics)
            self.assertEqual(spec["onset"], 220)
