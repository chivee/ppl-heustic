"""Recreate the paired estimates and control effects from frozen data."""

import json

import numpy as np

from direct.score import insist
from pressure.study import GROUPS, METHODS, RESULTS, TIMES, N, check, design, read_key

NAMES = ("friction_mae", "walker", "always", "raw", "threshold", "median5")


def load(folder=RESULTS):
    check()
    data = []
    key = read_key(folder / "seed.txt")
    with (folder / "trials.jsonl").open() as f:
        for spec, line in zip(design(key), f, strict=True):
            r = json.loads(line)
            insist(r["spec"] == spec and set(r["rows"]) == set(METHODS), "wrong pairing")
            for m, tr in r["rows"].items():
                insist(
                    type(tr["steps"]) is int
                    and 0 < tr["steps"] <= 1000
                    and np.isfinite(tr["score"]),
                    "bad return",
                )
                if m in ("impact", "always"):
                    insist(
                        0 <= tr["applied"] <= max(0, tr["steps"] - 380), "bad intervention count"
                    )
                    if tr["applied"] == 0:
                        insist(
                            all(tr[k] == r["rows"]["walker"][k] for k in ("steps", "score")),
                            "unexpected difference",
                        )
            ref = r["rows"]["walker"]
            readings = ref["estimates"]
            insist(
                set(readings)
                == {"last"} | {str(t) for t in TIMES if spec["onset"] + t < ref["steps"]},
                "wrong timestamps",
            )
            for pair in readings.values():
                insist(
                    len(pair) == 2 and all(0.74999 <= v <= 1.25001 for v in pair), "bad estimate"
                )
            data.append(r)
    insist(len({r["spec"]["seed"] for r in data}) == len(GROUPS) * N, "reused seed")
    return data


def error(row, t):
    measurements = row["rows"]["walker"]["estimates"]
    return abs(
        np.array(measurements.get(str(t), measurements["last"])) - row["spec"]["friction_scale"]
    )


def delta(row):
    old, new = error(row, 250)
    scores = row["rows"]
    return [old - new] + [scores["impact"]["score"] - scores[m]["score"] for m in NAMES[1:]]


def compare(data):
    rng = np.random.default_rng(192045)
    diff = np.array([delta(r) for r in data]).reshape(len(GROUPS), N, len(NAMES))
    draws = np.zeros((40000, len(NAMES)))
    for name, group in zip(GROUPS, diff, strict=True):
        parts = (group[::2], group[1::2]) if name in ("combined", "surface") else (group,)
        for a in parts:
            ix = rng.integers(len(a), size=(len(draws), len(a)))
            for j in range(0, len(draws), 1000):
                draws[j : j + 1000] += a[ix[j : j + 1000]].mean(axis=1) / (len(parts) * len(GROUPS))
    low, high = np.quantile(draws, [0.05 / 12, 1 - 0.05 / 12], axis=0)
    return {
        m: {"mean": diff[:, :, i].mean(), "low": low[i], "high": high[i], "pass": bool(low[i] > 0)}
        for i, m in enumerate(NAMES)
    }


def describe(data):
    observed = {}
    for t in TIMES:
        subset = [r for r in data if str(t) in r["rows"]["walker"]["estimates"]]
        observed[str(t)] = {
            "n": len(subset),
            "mae": np.mean([error(r, t) for r in subset], axis=0).tolist() if subset else None,
        }
    return {
        "n": len(data),
        "mean": {m: np.mean([r["rows"][m]["score"] for r in data]) for m in METHODS},
        "full": {m: sum(r["rows"][m]["steps"] == 1000 for r in data) for m in METHODS},
        "applied": {
            m: sum(r["rows"][m]["applied"] > 0 for r in data) for m in ("impact", "always")
        },
        "wins": {
            m: sum(r["rows"]["impact"]["score"] > r["rows"][m]["score"] for r in data)
            for m in NAMES[1:]
        },
        "ties": {
            m: sum(r["rows"]["impact"]["score"] == r["rows"][m]["score"] for r in data)
            for m in NAMES[1:]
        },
        "mae": np.mean([error(r, 250) for r in data], axis=0).tolist(),
        "mae_if_constant": np.mean([abs(1 - r["spec"]["friction_scale"]) for r in data]),
        "observed": observed,
    }


def summary(data):
    return {
        "comparisons": compare(data),
        "total": describe(data),
        "groups": {f: describe([r for r in data if r["spec"]["family"] == f]) for f in GROUPS},
    }


if __name__ == "__main__":
    print(json.dumps(summary(load()), indent=2, allow_nan=False))
