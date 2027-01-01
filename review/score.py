"""Compute paired estimates and validate full coverage. Positive deltas favor Adaptive."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
CONDITIONS = ("nominal", "obs_noise_0.05", "delay_1", "combined")
COMMON = ("raw", "predict", "threshold", "reset", "adaptive")


def read(file, seeds, methods):
    with (ROOT/file).open() as f:
        rows = list(csv.DictReader(f))
    by_key = {(int(x['seed']), x['condition'], x['method']): x for x in rows}
    expected = {(s, c, m) for s in seeds for c in CONDITIONS for m in methods}
    assert set(by_key) == expected and len(by_key) == len(rows)
    for x in rows:
        assert 0 <= int(x["gated"]) < int(x["steps"]) <= 1000
        assert np.isfinite(float(x["return"]))
        if file == 'torso.csv':
            assert x['config'] == '1'
    return by_key


def summarize(data, seeds, methods):
    rng = np.random.default_rng(123091)
    draws = rng.integers(len(seeds), size=(10000, len(seeds)))
    out = {}
    for condition in CONDITIONS:
        values = {m: np.array([float(data[s, condition, m]["return"]) for s in seeds])
                  for m in methods}
        scores = {}
        for m in methods:
            diff = values["adaptive"] - values[m]
            scores[m] = dict(mean=float(values[m].mean()), diff=float(diff.mean()),
                             ci95=np.quantile(diff[draws].mean(1), [.025,.975]).tolist(),
                             wins=int((diff > 0).sum()), ties=int((diff == 0).sum()))
        out[condition] = scores
    out["nominal_retention"] = out["nominal"]["adaptive"]["mean"]/out["nominal"]["raw"]["mean"]
    return out


if __name__ == "__main__":
    original, fresh, revision = range(100,110), range(51001,51065), range(62001,62065)
    methods = COMMON + ('ema70', 'single02')
    v1 = read("walker.csv", [*original, *fresh], methods)
    v2 = read("torso.csv", revision, COMMON)
    print(json.dumps(dict(public=summarize(v1, original, methods),
                          first=summarize(v1, fresh, methods),
                          revision=summarize(v2, revision, COMMON)), indent=2))
