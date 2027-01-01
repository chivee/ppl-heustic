"""Post hoc stress test of the assumption that regimes persist across sites."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import prepare, replay
from upstream import LENGTH, PANEL, STREAMS

PERIODS = (1, 2, 3, 4, 6, 8, 12, 24, 48)


def stress(i):
    with gzip.open(PANEL / f"{i:03d}.jsonl.gz", "rt") as f:
        pairs = [prepare(row) for row in map(json.loads, f)]
    sites = [s for s, _ in pairs]
    base = np.array([b['revise'] for _, b in pairs])
    out = []
    for period in PERIODS:
        schedule = (np.arange(LENGTH) // period) % 2
        trial = replay(sites, schedule)
        out.append((base - trial["adaptive"]).mean(axis=(0, 2)))
    return out


if __name__ == '__main__':
    values = np.stack([stress(i) for i in range(STREAMS)])
    draws = np.random.default_rng(82763).integers(STREAMS, size=(10000, STREAMS))
    print(json.dumps({k: dict(saved=values[:, j].mean(0).tolist(),
                              ci95=np.quantile(values[:, j][draws].mean(1), [.025, .975], axis=0).T.tolist())
                      for j, k in enumerate(PERIODS)}, indent=2))
