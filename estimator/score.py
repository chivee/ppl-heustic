"""Audit the paired estimator study and recompute its three pre-defined contrasts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from direct.score import insist
from estimator.study import (
    CHECKPOINTS,
    FAMILIES,
    METHODS,
    N,
    ROOT,
    check,
    conditions,
    read_key,
    run,
    setup,
)

DATA = ROOT / "results"
ESTIMATORS = ("adaptive", "median5", "median15")
CONTRASTS = (("adaptive", "median5"), ("adaptive", "median15"), ("hold", "adaptive"))


def load(folder=DATA):
    check()
    key = read_key(folder / "seed.txt")
    records = []
    with (folder / "paired.jsonl").open() as f:
        for spec, line in zip(conditions(key), f, strict=True):
            r = json.loads(line)
            insist(r["spec"] == spec, "changed world")
            mass = spec.get("mass", setup(spec)[2].get("mass_scale", 1.0))
            insist(r["mass"] == mass, "changed mass")
            rows = r["rows"]
            insist(set(rows) == set(METHODS), "missing control")
            for name, row in rows.items():
                fields = {"steps", "score"}
                if name == "reference":
                    fields.add("measurements")
                insist(
                    set(row) == fields
                    and type(row["steps"]) is int
                    and 0 < row["steps"] <= 1000
                    and np.isfinite(row["score"]),
                    "bad episode",
                )
            ref = rows["reference"]
            measurements = ref["measurements"]
            expected = {str(t) for t in CHECKPOINTS if spec.get("onset", 0) + t < ref["steps"]}
            insist(set(measurements) == expected, "censored or added measurement")
            for values in measurements.values():
                insist(
                    set(values) == set(ESTIMATORS)
                    and all(0.7599999 <= x <= 1.2400001 for x in values.values()),
                    "bad estimates",
                )
            records.append(r)
    insist(len(set(item["spec"]["seed"] for item in records)) == len(FAMILIES) * N, "seed reuse")
    return records


def summarize(records):
    scores = {k: np.array([r["rows"][k]["score"] for r in records]) for k in METHODS}
    errors = {}
    for t in map(str, CHECKPOINTS):
        pairs = [
            (r["mass"], r["rows"]["reference"]["measurements"][t])
            for r in records
            if t in r["rows"]["reference"]["measurements"]
        ]
        if pairs:
            errors[t] = dict(
                n=len(pairs),
                mae={
                    k: np.mean([abs(truth - values[k]) for truth, values in pairs])
                    for k in ESTIMATORS
                },
            )
    return dict(
        n=len(records),
        mean={k: float(v.mean()) for k, v in scores.items()},
        full={k: sum(r["rows"][k]["steps"] == 1000 for r in records) for k in METHODS},
        mae_by_step=errors,
    )


def paired(records):
    scores = np.array(
        [[r["rows"][a]["score"] - r["rows"][b]["score"] for a, b in CONTRASTS] for r in records]
    )
    rng = np.random.default_rng(230517)
    draws = np.zeros((40000, len(CONTRASTS)))
    for i, family in enumerate(FAMILIES):
        part = scores[i * N : (i + 1) * N]
        groups = (part[::2], part[1::2]) if family.startswith("switch") else (part,)
        for g in groups:
            size = len(g)
            indices = rng.integers(size, size=(len(draws), size))
            for j in range(0, len(draws), 1000):
                draws[j : j + 1000] += g[indices[j : j + 1000]].mean(axis=1) / (
                    len(FAMILIES) * len(groups)
                )
    lo, hi = np.quantile(draws, [0.05 / 6, 1 - 0.05 / 6], axis=0)
    return {
        a + "_minus_" + b: dict(
            delta=scores[:, j].mean(),
            low=lo[j],
            high=hi[j],
            wins=int((scores[:, j] > 0).sum()),
            ties=int((scores[:, j] == 0).sum()),
            losses=int((scores[:, j] < 0).sum()),
            improved=bool(lo[j] > 0),
        )
        for j, (a, b) in enumerate(CONTRASTS)
    }


def result(records):
    return dict(
        total=summarize(records),
        paired=paired(records),
        families={f: summarize([r for r in records if r["spec"]["family"] == f]) for f in FAMILIES},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    records = load()
    if args.replay:
        with ProcessPoolExecutor(4) as pool:
            for r, trial in zip(records, pool.map(run, [r["spec"] for r in records]), strict=True):
                insist(r == trial, f"replay mismatch {r['spec']}")
    print(json.dumps(result(records), allow_nan=False, indent=2))
