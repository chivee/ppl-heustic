"""Matched error and return contrasts, including trajectories that stopped early."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json

import numpy as np

from direct.score import insist
from estimator.study import setup
from evidence.study import FAMILIES, N, METHODS, ROOT, TIMES, conditions, read, run, verify

DATA = ROOT / "results"
COMPARISONS = (
    "error_adaptive_minus_quick",
    "error_median5_minus_quick",
    "return_quick_minus_adaptive",
    "return_quick_minus_median5",
)


def load(folder=DATA):
    verify()
    records = []
    with (folder / "trials.jsonl").open() as f:
        for s, line in zip(conditions(read(folder / "seed.txt")), f, strict=True):
            block = json.loads(line)
            insist(s == block["spec"], "changed condition")
            expected = s.get("mass", setup(s)[2].get("mass_scale", 1.0))
            insist(block["mass"] == expected, "wrong mass")
            rows = block["rows"]
            insist(set(rows) == set(METHODS), "missing policy")
            for r in rows.values():
                insist(
                    type(r["steps"]) is int and 1 <= r["steps"] <= 1000 and np.isfinite(r["score"]),
                    "bad trajectory",
                )
            ref = rows["reference"]
            entries = ref["measurements"]
            insist(
                set(entries)
                == {"last"} | {str(k) for k in TIMES if s.get("onset", 0) + k < ref["steps"]},
                "bad timestamps",
            )
            for row in entries.values():
                insist(
                    set(row) == {"quick", "adaptive", "median5", "quick_sd", "adaptive_sd"},
                    "missing estimate",
                )
                insist(
                    all(0.75999 <= row[m] <= 1.24001 for m in METHODS[:-1])
                    and all(0 <= row[m + "_sd"] <= 0.241 for m in ("quick", "adaptive")),
                    "invalid estimate",
                )
            records.append(block)
    insist(len({r["spec"]["seed"] for r in records}) == len(FAMILIES) * N, "reused seed")
    return records


def sample(r, t=100):
    series = r["rows"]["reference"]["measurements"]
    return series.get(str(t), series["last"])


def error(r, m, t=100):
    return abs(sample(r, t)[m] - r["mass"])


def describe(rows):
    def observed(t):
        subset = [r for r in rows if str(t) in r["rows"]["reference"]["measurements"]]
        return dict(
            n=len(subset),
            mae={m: np.mean([error(r, m, t) for r in subset]) for m in METHODS[:-1]}
            if subset
            else {},
        )

    return dict(
        n=len(rows),
        scores={m: np.mean([r["rows"][m]["score"] for r in rows]) for m in METHODS},
        full={m: sum(r["rows"][m]["steps"] == 1000 for r in rows) for m in METHODS},
        mae={m: np.mean([error(r, m) for r in rows]) for m in METHODS[:-1]},
        within_two_sd={
            m: float(np.mean([error(r, m) <= 2 * sample(r)[m + "_sd"] for r in rows]))
            for m in ("adaptive", "quick")
        },
        observed={str(t): observed(t) for t in TIMES},
    )


def differences(r):
    out = []
    for m in ("adaptive", "median5"):
        out.append(error(r, m) - error(r, "quick"))
    for m in ("adaptive", "median5"):
        out.append(r["rows"]["quick"]["score"] - r["rows"][m]["score"])
    return out


def paired(data):
    delta = np.array([differences(r) for r in data])
    rng = np.random.default_rng(641511)
    draws = np.zeros((40000, 4))
    for j, name in enumerate(FAMILIES):
        subset = delta[j * N : (j + 1) * N]
        parts = [subset[::2], subset[1::2]] if name.startswith("switch") else [subset]
        for part in parts:
            ix = rng.integers(len(part), size=(len(draws), len(part)))
            for i in range(0, len(draws), 1000):
                draws[i : i + 1000] += part[ix[i : i + 1000]].mean(axis=1) / (
                    len(parts) * len(FAMILIES)
                )
    low, high = np.quantile(draws, [0.00625, 0.99375], axis=0)
    return {
        name: dict(mean=delta[:, i].mean(), low=low[i], high=high[i], improved=bool(low[i] > 0))
        for i, name in enumerate(COMPARISONS)
    }


def result(data):
    return dict(
        paired=paired(data),
        total=describe(data),
        by_family={
            family: describe([r for r in data if r["spec"]["family"] == family])
            for family in FAMILIES
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    data = load()
    if args.replay:
        with ProcessPoolExecutor(4) as pool:
            for r, x in zip(data, pool.map(run, [r["spec"] for r in data]), strict=True):
                insist(r == x, f"replay mismatch {r['spec']}")
    print(json.dumps(result(data), indent=2, allow_nan=False))
