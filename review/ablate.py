"""Post hoc diagnostic on the same cache data, not a fresh confirmatory test."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive import Adaptive
from evaluate import prepare, schedule, WORLDS
from upstream import PANEL, STREAMS


def group(i):
    with gzip.open(PANEL / f"{i:03d}.jsonl.gz", "rt") as f:
        data_raw = list(map(json.loads, f))
        data = [prepare(row) for row in data_raw]
    seq = schedule('one_switch', i)
    metrics = {}
    for branch in range(2):
        models = dict(mixture=Adaptive(), single02=Adaptive((.02,)), single10=Adaptive((.10,)),
                      reset=Adaptive((.5,)))
        for j, w in enumerate(seq ^ branch):
            sites, scores = data[j]
            site = sites[w]
            evidence = site.evidence
            for name, agent in models.items():
                # Separate the latent-state forecast from its 3:1 decision tilt.
                q = (agent.keep * agent.weight).sum(axis=0)
                clean, _ = evidence.update(q)
                tilted, _ = agent.step(evidence)
                for label, p in [(name, tilted), (name+'_untilted', clean)]:
                    loss = site.score(p)
                    if label == 'reset':
                        np.testing.assert_array_equal(loss, scores['revise'][w])
                    # Here we score the probability B wins, not whether actions are right.
                    obs = np.array(data_raw[j][WORLDS[w]]['test'])[:, :, 1:]
                    y = (obs[..., 0] > obs[..., 1]).mean(0)
                    squared = y*(1-p)**2 + (1-y)*p**2
                    brier = (squared*site.unseen).sum(1)/site.unseen.sum(1)
                    metrics.setdefault(label, np.zeros((2, 2)))[w] += [loss.mean(), brier.mean()]
    return {k: v/len(seq) for k, v in metrics.items()}


if __name__ == '__main__':
    groups = [group(i) for i in range(STREAMS)]
    draws = np.random.default_rng(36001).integers(STREAMS, size=(10000, STREAMS))
    estimates = {k: np.stack([g[k] for g in groups]) for k in groups[0]}
    out = {}
    for name, vals in estimates.items():
        diff = (vals - estimates['mixture']).mean(axis=1)
        out[name] = dict(misses=vals.mean(axis=0)[:, 0].tolist(),
                         brier=vals.mean(axis=0)[:, 1].tolist(),
                         equal_world_delta_vs_mixture=diff.mean(0).tolist(),
                         paired_ci95=np.quantile(diff[draws].mean(axis=1),[.025,.975],axis=0).T.tolist())
    print(json.dumps(out, indent=2))
