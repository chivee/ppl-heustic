import unittest

import numpy as np

from adaptive import Adaptive, GROUPS, observe
from planner import Planner


class TestAdaptive(unittest.TestCase):
    def setUp(self):
        self.order = np.array([1, 4, 7, 11, 5, 0, 6, 12, 2, 3, 10, 15])
        self.pairs = np.array([[60, 30] if x else [80, 128] for x in
                               (1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1)])

    def test_exact_mixture(self):
        # Enumerate all 30 hypotheses independently using ordinary likelihoods.
        evidence = observe(3, self.order, self.pairs)
        p, post = evidence.update(.75)
        for k in range(1, 13):
            mass = same = 0
            pred = np.zeros(16)
            for j, g in enumerate(GROUPS):
                for direction in (-1, 1):
                    q = .5 + .35 * direction * g
                    w = .75 / 2 if j == 3 else .25 / 28
                    for x, (a, b) in zip(self.order[:k], self.pairs[:k]):
                        w *= q[x] if a > b else 1 - q[x]
                    pred += w * q
                    mass += w
                    if j == 3:
                        same += w
            self.assertAlmostEqual(post[k-1], same / mass)
            np.testing.assert_allclose(p[k-1], pred / mass)

    def test_no_lookahead_or_sharing_between_budgets(self):
        full = Adaptive()
        separate = [Adaptive() for _ in self.order]
        for site in range(10):
            pairs = np.roll(self.pairs, site, axis=0)
            p, _ = full.step(observe(site, self.order, pairs))
            for k, agent in enumerate(separate, 1):
                one, _ = agent.step(observe(site, self.order[:k], pairs[:k]))
                np.testing.assert_allclose(p[k-1], one[-1])
                self.assertAlmostEqual(full.prior[k-1], agent.prior[-1])

    def test_uninformative_and_independent(self):
        ev = observe(4, self.order, self.pairs)
        self.assertAlmostEqual(ev.ratio[0], 1)
        agent = Adaptive((.5,))
        for _ in range(5):
            p, _ = agent.step(ev)
            np.testing.assert_allclose(p, ev.update(.75)[0])
            np.testing.assert_allclose(agent.prior, .75)

    def test_response_and_recovery(self):
        agent = Adaptive()
        for j, expected in [(0, True), (2, False), (0, True)]:
            pairs = np.where((GROUPS[j, self.order] > 0)[:, None], [60, 30], [80, 128])
            for _ in range(8):
                agent.step(observe(0, self.order, pairs))
            self.assertEqual(agent.prior[-1] > .75, expected)
            np.testing.assert_allclose(agent.weight.sum(0), 1)


class TestPlanner(unittest.TestCase):
    def test_observes_only_six_bills_and_is_independent_of_other_queues(self):
        plan = Planner(np.array([[60, 30], [80, 128]]))
        queue = np.array([[3, 5, 0, 6, 2, 4, 11, 10], [4, 8, 7, 0, 2, 1, 11, 9]])
        def play(batch):
            seen = []
            def reveal(x, arm):
                seen.append(x.copy())
                return np.where(x % 2 == 0, 60 - 30*arm, 80 + 48*arm)
            result = plan.play(batch, reveal)
            self.assertEqual(len(seen), 6)
            np.testing.assert_array_equal(np.stack(seen, axis=1), result[2])
            np.testing.assert_array_equal(result[2][:, :2], batch[:, :2])
            for menu, picked in zip(batch, result[2]):
                self.assertTrue(set(picked) <= set(menu))
                self.assertEqual(len(set(picked)), 6)
            return result
        joint = play(queue)
        for i in range(2):
            for a, b in zip(joint, play(queue[i:i+1])):
                np.testing.assert_array_equal(a[i], b[0])


if __name__ == '__main__':
    unittest.main()
