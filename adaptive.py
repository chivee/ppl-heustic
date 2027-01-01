"""Bayesian cache policy. Inputs are costs of observed probes, never test data."""
from dataclasses import dataclass

import numpy as np

# Same hypothesis family as upstream: 15 partitions and two possible orientations.
GROUPS = np.array([[1 if (m & x).bit_count() % 2 else -1 for x in range(16)]
                   for m in range(1, 16)])
RULES = np.vstack((GROUPS, -GROUPS))
LOG_ODDS = np.log(0.85 / 0.15)
THRESHOLD = 0.60000000001


def fit_partition(history):
    """Estimate the historical partition, marginalizing each site's orientation."""
    wins = np.sign(history[..., 0] - history[..., 1])
    margin = wins @ GROUPS.T * (LOG_ODDS / 2)
    likelihood = np.logaddexp(margin, -margin)
    return int(np.argmax(np.round(np.sort(likelihood, axis=0).sum(0), 10)))


@dataclass(frozen=True)
class Evidence:
    ratio: np.ndarray  # marginal likelihood of retention divided by that of change
    kept: np.ndarray   # P(B wins | observations, historical partition retained)
    changed: np.ndarray

    def update(self, prior):
        numerator = prior * self.ratio
        posterior = numerator / (numerator + (1 - prior))
        p = self.changed + posterior[..., None] * (self.kept - self.changed)
        return p, posterior


def observe(partition, contexts, costs):
    """Return all causal prefixes. Each k is a separate budget, not a new site."""
    contexts = np.asarray(contexts)
    costs = np.asarray(costs)
    if costs.shape != (len(contexts), 2) or not 1 <= len(contexts) <= 16:
        raise ValueError("Pass one pair of observed costs for each context")
    wins = np.sign(costs[:, 0] - costs[:, 1])
    steps = RULES[:, contexts].T * wins[:, None] * (LOG_ODDS / 2)
    # All hypotheses share the same likelihood normalization for a given k.
    likelihood = np.exp(np.cumsum(steps, axis=0))
    match = np.arange(30) % 15 == partition

    def conditional(mask):
        w = likelihood[:, mask]
        return w.mean(1), 0.5 + 0.35 * (w @ RULES[mask]) / w.sum(1)[:, None]

    kept, p_keep = conditional(match)
    changed, p_change = conditional(~match)
    return Evidence(kept / changed, p_keep, p_change)


@dataclass
class Filter:
    """One scalar per independent budget. Never receives labels or deployment losses."""
    hazard: float = 1 / 48
    prior: float | np.ndarray = 0.75

    def step(self, evidence):
        p, posterior = evidence.update(self.prior)
        # Propagate uncertainty through a symmetric two-state Markov transition.
        self.prior = self.hazard + (1 - 2 * self.hazard) * posterior
        return p, posterior


class Adaptive:
    """Online prior from past Bayes factors, independently for each trial budget.

    The latent state is whether a site's partition follows its own history, not
    which partition that is. Marginalize over possible switching rates, including
    an independent-site model. Use the original 3:1 preference only at decision
    time so it cannot accumulate as spurious evidence across sites.
    """
    def __init__(self, hazards=(0.02, 0.10, 0.5)):
        self.h = np.asarray(hazards, dtype=float)[:, None]
        self.keep = np.full_like(self.h, 0.5)
        self.weight = np.full_like(self.h, 1.0 / len(hazards))

    @property
    def prior(self):
        retained = (self.keep * self.weight).sum(axis=0)
        return 3 * retained / (1 + 2 * retained)

    def step(self, evidence):
        # The current prediction uses the pre-site prior and this prefix exactly once.
        result = evidence.update(self.prior)
        same = self.keep * evidence.ratio
        marginal = same + (1 - self.keep)
        self.weight = self.weight * marginal
        self.weight /= self.weight.sum(axis=0)
        self.keep = self.h + (1 - 2 * self.h) * (same / marginal)
        return result
