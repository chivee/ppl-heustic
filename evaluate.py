"""Replay matched counterfactual streams. python3 -B evaluate.py > results/stream.json"""
import gzip
import json
import sys
from dataclasses import dataclass

import numpy as np

from adaptive import Adaptive, Evidence, Filter, THRESHOLD, fit_partition, observe
from upstream import HLE, LENGTH, PANEL, STREAMS, WAVE

sys.path.insert(0, str(HLE / "history"))
import learn

WORLDS = ("kept", "changed")
BASES = ("fixed", "revise", "fresh", "other", "random", "shrink", "diagonal",
         "shrink_rand", "prior_mean", "always_a")
SCENARIOS = ("one_switch", "constant", "frequent", "independent")
K = np.arange(1, 13)


@dataclass
class Site:
    evidence: Evidence
    unseen: np.ndarray
    costs: np.ndarray

    def score(self, p):
        action = p > THRESHOLD
        loss = np.where(action, self.costs[:, 1], self.costs[:, 0])
        return (loss * self.unseen).sum(1) / (16 - K)


def prepare(row):
    old = np.array(row["old"])
    part = fit_partition(old[:, :, 1:])
    assert part == learn.fit(old)
    order = np.array(row["order"])
    assert len(np.unique(order)) == len(order) == 12
    unseen = np.cumsum(np.eye(16)[order], axis=0) == 0
    scores = {name: np.full((2, 12), np.nan) for name in BASES}
    masks = {name: np.zeros((2, 12), dtype=int) for name in BASES}
    for world, method, k, score, mask in row["scores"]:
        index = WORLDS.index(world), k - 1
        assert np.isnan(scores[method][index])
        scores[method][index] = score
        masks[method][index] = mask
    for m in ("half", "reset"):
        scores[m] = np.empty((2, 12))
    sites = []
    for w, name in enumerate(WORLDS):
        pair = np.array(row[name]["observations"])[:, 1:]
        ev = observe(part, order, pair)
        cost = np.array(row[name]["test"])[:, :, 1:].mean(0)
        site = Site(ev, unseen, cost)
        sites.append(site)
        for m in BASES:
            actions = (masks[m][w, :, None] >> np.arange(16)) & 1
            np.testing.assert_allclose(site.score(actions), scores[m][w], atol=1e-11, rtol=0)
        for m, prior in (("fixed", 1.), ("revise", .75), ("fresh", 1/15)):
            p, _ = ev.update(prior)
            assert np.array_equal((p > THRESHOLD) @ (1 << np.arange(16)), masks[m][w])
        scores["half"][w] = site.score(ev.update(.5)[0])
        scores["reset"][w] = site.score(Adaptive().step(ev)[0])
    assert np.array_equal(scores["reset"], scores["revise"])
    return sites, scores


def schedule(kind, group):
    rng = np.random.default_rng([20260822, group])
    if kind == "one_switch":
        return (np.arange(LENGTH) >= rng.integers(12, 37)).astype(int)
    if kind == "constant":
        return np.zeros(LENGTH, int)
    rate = dict(frequent=1/8, independent=1/2)[kind]
    return np.cumsum(rng.random(LENGTH) < rate) % 2


def replay(sites, sequence):
    # Stream order/labels are private to this evaluator. Each policy receives a
    # single site's evidence in isolation. All budget columns evolve independently.
    names = ("adaptive", "plain_filter", "prior", "posterior", "iid_weight")
    traces = {name: np.full((LENGTH, 2, 12), np.nan) for name in names}
    for start in (0, 1):
        agent, plain = Adaptive(), Filter()
        for t, w in enumerate(sequence ^ start):
            s = sites[t][w]
            traces["prior"][t, w] = agent.prior
            pred, posterior = agent.step(s.evidence)
            traces["posterior"][t, w] = posterior
            traces["iid_weight"][t, w] = agent.weight[-1]
            traces["adaptive"][t, w] = s.score(pred)
            traces["plain_filter"][t, w] = s.score(plain.step(s.evidence)[0])
    assert all(np.isfinite(x).all() for x in traces.values())
    return traces


def group_scores(group):
    data, base = [], []
    with gzip.open(PANEL / f"{group:03d}.jsonl.gz", "rt") as f:
        for t, row in enumerate(map(json.loads, f)):
            assert (row["wave"], row["block"]) == (WAVE, group * LENGTH + t)
            site, scores = prepare(row)
            data.append(site)
            base.append(scores)
    assert len(data) == LENGTH
    result = {m: np.mean([b[m] for b in base], axis=0) for m in base[0]}
    for kind in SCENARIOS:
        sequence = schedule(kind, group)
        traces = replay(data, sequence)
        for key, values in traces.items():
            result[f"{kind}/{key}"] = values.mean(0)
        if kind == "one_switch":
            cut = np.flatnonzero(sequence)[0]
            # Line up both directions around the hidden transition for plotting.
            # Columns refer to the world AFTER switching, even for t < 0.
            aligned = traces["prior"][cut-12:cut+12].mean(2)
            aligned[:12] = aligned[:12, ::-1].copy()
            result["transition"] = aligned
            for key in ("prior", "adaptive"):
                result[f"before/{key}"] = traces[key][cut-4:cut].mean(0)
                result[f"first/{key}"] = traces[key][cut]
                result[f"late/{key}"] = traces[key][cut+8:cut+12].mean(0)
    return result


def summarize(groups):
    values = {key: np.stack([g[key] for g in groups]) for key in groups[0]}
    transition = values.pop("transition").mean(0)
    draws = np.random.default_rng(20260823).integers(len(groups), size=(10000, len(groups)))
    def compare(base, candidate):
        delta = (values[base] - values[candidate]).mean(2)
        bounds = np.quantile(delta[draws].mean(1), [.0125, .9875], axis=0)
        return {w: dict(saved=float(delta[:, i].mean()), ci97_5=bounds[:, i].tolist(),
                        groups_won=int(np.sum(delta[:, i] > 0)))
                for i, w in enumerate(WORLDS)}
    averages = {name: dict(zip(WORLDS, v.mean((0, 2)).tolist())) for name, v in values.items()}
    comparisons = {s: compare("revise", s + "/adaptive") for s in SCENARIOS}
    return dict(wave=WAVE, groups=len(groups), sites_per_group=LENGTH, means=averages,
                switch_prior=dict(offset=list(range(-12, 12)),
                                  to_kept=transition[:, 0].tolist(),
                                  to_changed=transition[:, 1].tolist()),
                vs_revise=comparisons,
                group_savings=(values["revise"] - values["one_switch/adaptive"]).mean(2).tolist(),
                primary_success=all(d["ci97_5"][0] > 0 for d in comparisons["one_switch"].values()),
                other_comparisons={m: compare(m, "one_switch/adaptive")
                                   for m in ("fixed", "fresh", "other", "half", "one_switch/plain_filter")},
                by_budget={name: dict(zip(WORLDS, v.mean(0).tolist())) for name, v in values.items()})


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks execute")
    print(json.dumps(summarize([group_scores(i) for i in range(STREAMS)]), indent=2,
                     allow_nan=False))
