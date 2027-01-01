import unittest

from inertia.contest import contest, rank, SIZE, switches, TARGETS


def fixture(i):
    def episode(score, steps=900):
        return {"score": float(score), "steps": steps}
    # The five targets have four different optima. The early failure at trial 3
    # satisfies the witness rule, but has less regret than trial 7.
    return dict(raw=episode({3: 4200, 6: 7900}.get(i, 1000)),
                threshold=episode({7: 8000}.get(i, 1000)),
                adaptive=episode(0 if i == 5 else 2000, 300 if i == 3 else 700))


class SearchTests(unittest.TestCase):
    def test_target_specific_parents(self):
        def evaluate(jobs):
            return [fixture(c.trial) for c in jobs]
        records, paths, best = contest(1729, evaluate)
        self.assertEqual(len({c.seed for c in records}), SIZE)
        for target, expected in zip(TARGETS, (3, 7, 6, 7, 5), strict=True):
            for group, selection in zip(paths[target], best[target], strict=True):
                self.assertEqual([c.trial for c in group], list(range(8)))
                self.assertIs(group[expected], selection)
                self.assertEqual(len({c.seed for c in group}), 1)
                for c in group:
                    self.assertTrue(all(0 <= x <= 1 for x in c.point))
        self.assertEqual(paths["raw"][0][:4], paths["lowest"][0][:4])
        self.assertEqual(paths["raw"][0][:6], paths["stronger"][0][:6])
        self.assertNotEqual(paths["raw"][0][4:6], paths["lowest"][0][4:6])
        self.assertNotEqual(paths["raw"][0][6:], paths["lowest"][0][6:])
        self.assertEqual(records, contest(1729, evaluate)[0])

    def test_shared_trials_and_ties(self):
        records, _, best = contest(12, lambda jobs: [fixture(0)]*len(jobs))
        self.assertEqual(len(records), SIZE*8)
        self.assertTrue(all(c.trial == 0 for picks in best.values() for c in picks))
        with self.assertRaises(ValueError):
            rank(fixture(0), "unknown")
        changes = switches(12)
        self.assertEqual(len({s["seed"] for s in changes}), 96)
        self.assertTrue(all(140 <= s["onset"] <= 300 for s in changes))
        self.assertFalse({c.seed for c in records} & {s["seed"] for s in changes})
