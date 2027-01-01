"""Bayesian experiment design for the upstream activecache queue.

After two forced jobs a decision tree explores four more jobs. No fitted weights
from other queues, no world ID, and only the cost of the executed arm.
"""
from itertools import combinations, product

import numpy as np


def levels():
    """Compact tree: observing the same subset in different orders gives one state."""
    states = []
    for size in range(5):
        level = []
        for subset in combinations(range(6), size):
            for outcomes in product((0, 1), repeat=size):
                row = [-1] * 6
                for j, y in zip(subset, outcomes):
                    row[j] = y
                level.append(tuple(row))
        states.append(level)
    for t in range(4):
        lookup = {row: i for i, row in enumerate(states[t+1])}
        jobs = np.array([[x for x in range(6) if row[x] == -1] for row in states[t]])
        child = np.array([[[lookup[row[:j]+(y,)+row[j+1:]] for y in (0, 1)] for j in js]
                          for row, js in zip(states[t], jobs)])
        yield jobs, child


TREE = tuple(levels())
X = np.arange(16)
# Two orientations of each of the four original features.
H = np.array([((X >> j) & 1) ^ flip for j in (2, 0, 1, 3) for flip in (0, 1)])


class Planner:
    def __init__(self, past, reliability=.85, old=.56, price=.1, outside=1.0):
        a, b = past.T
        y = a > b
        self.rate = (1-reliability) + (2*reliability-1) * H
        self.prior = np.array([old/2]*2 + [(1-old)/6]*6)
        self.price = price
        self.outside = outside
        # Match the original observer. Calibrate the cutoff from historic costs.
        self.cut = np.array([min((np.sum((arm <= t) != y), t) for t in range(129))[1]
                             for arm in (a, b)])
        losses = np.stack([past[y == i].mean(0) for i in (0, 1)])
        self.loss = losses[0] + self.rate[..., None]*(losses[1]-losses[0])
        self.saving = self.loss[..., 0] - self.loss[..., 1]

    def plan(self, queue, initial):
        """Compute all legal future branches using predicted, not realized, costs.

        Assuming the calibrated binary signal identifies the winner, either arm
        gives the same information. Joint masses include the probability of the
        path, so continuation values simply add across its two children.
        """
        menu = queue[:, 2:]
        plus = self.rate.T[menu]
        masses = [initial[:, None, :]]
        immediate = []
        for jobs, child in TREE:
            w = masses[-1]
            x = menu[:, jobs]
            # Arm choice is greedy given the current belief.
            if self.price:
                costs = np.stack([w @ self.loss[..., a] for a in (0, 1)], axis=-1)
                immediate.append(np.take_along_axis(costs.min(-1), x, axis=2))
            prob = plus[:, jobs]
            children = np.empty((len(queue), child.max()+1, 8))
            # Every path to a shared node produces identical weights, up to roundoff.
            children[:, child[..., 0]] = w[:, :, None, :] * (1 - prob)
            children[:, child[..., 1]] = w[:, :, None, :] * prob
            masses.append(children)

        # Value deployment on both the eight held-out types and all sixteen.
        target = np.full((len(queue), 16), 1 - self.outside)
        absent = ~np.any(X[None, None, :] == queue[..., None], axis=1)
        target += 2 * self.outside * absent
        # Relative to always choosing A, whose expected cost is order-independent.
        value = (np.maximum(masses[-1] @ self.saving, 0) * target[:, None]).sum(-1)
        choices = []
        for t in reversed(range(4)):
            _, child = TREE[t]
            score = value[:, child[..., 0]] + value[:, child[..., 1]]
            if self.price:
                score -= self.price * immediate[t]
            choices.append(np.round(score, 10).argmax(2))
            value = score.max(2)
        return choices[::-1]

    def play(self, queue, observe):
        """Vectorized independent queues. observe(x, arm) returns selected bills only."""
        n = len(queue)
        i = np.arange(n)
        weight = np.tile(self.prior, (n, 1))
        state = np.zeros(n, dtype=int)
        paid = np.zeros(n)
        order = []
        for t in range(6):
            if t < 2:
                x = queue[:, t]
            else:
                if t == 2:
                    tree = self.plan(queue, weight)
                jobs, child = TREE[t-2]
                pick = tree[t-2][i, state]
                x = queue[i, jobs[state, pick] + 2]
            arm = ((weight * self.saving.T[x]).sum(1) > 0).astype(int)
            bill = observe(x, arm)
            paid += bill
            order.append(x)
            signal = (bill <= self.cut[arm]).astype(int)
            likelihood = self.rate.T[x]
            weight *= np.where(signal[:, None], likelihood, 1-likelihood)
            weight /= weight.sum(1, keepdims=True)
            if t >= 2:
                state = child[state, pick, signal]
        return weight @ self.saving > 0, paid, np.stack(order, axis=1)
