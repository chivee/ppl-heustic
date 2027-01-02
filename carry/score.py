"""Verify all proposals then use only original scores, keeping falls and ties."""

import argparse
import json
from pathlib import Path

import numpy as np

from carry.study import FAMILIES, METHODS, RESULTS, N, check, read_key, search
from direct.score import insist
from inertia.score import check_record, outcome


def verify(folder=RESULTS):
    check()
    key = read_key(folder / "seed.txt")
    with (folder / "search.jsonl").open() as f:

        def load(cases):
            for c in cases:
                row = json.loads(next(f))
                check_record(c, row)
                r = row["rows"]
                insist(set(r) == set(METHODS), "missing control")
                for m in METHODS:
                    outcome({k: r[m][k] for k in ("score", "steps")})
                for k in ("light", "free"):
                    insist(0 <= r["smooth"][k] <= r["smooth"]["steps"], "bad counter")
                yield r

        log, picks = search(key, load)
        insist(next(f, None) is None, "extra observations")
    insist(len({c.seed for c in log}) == len(picks) == N * len(FAMILIES), "repeated seed")
    for c in picks:
        path = [p for p in log if p.seed == c.seed]
        insist([p.trial for p in path] == list(range(8)), "budget changed")
        insist(
            c == min(path, key=lambda p: log[p]["smooth"]["score"] - log[p]["median5"]["score"]),
            "wrong pick",
        )
    return log, picks


def describe(log, cases):
    values = np.array([[log[c][m]["score"] for m in METHODS] for c in cases])
    return {
        "n": len(cases),
        "means": dict(zip(METHODS, values.mean(axis=0), strict=True)),
        "full": {m: sum(log[c][m]["steps"] == 1000 for c in cases) for m in METHODS},
        "wins": {m: int(np.sum(values[:, -1] > values[:, i])) for i, m in enumerate(METHODS[:-1])},
        "wins_all": int(np.sum(values[:, -1] > np.max(values[:, :-2], axis=1))),
        "ties": {m: int(np.sum(values[:, -1] == values[:, i])) for i, m in enumerate(METHODS[:-1])},
        "light": sum(log[c]["smooth"]["light"] > 0 for c in cases),
        "free": sum(log[c]["smooth"]["free"] > 0 for c in cases),
    }


def compare(log, cases):
    diff = np.array(
        [[log[c]["smooth"]["score"] - log[c][m]["score"] for m in METHODS[:-1]] for c in cases]
    ).reshape(len(FAMILIES), N, -1)
    draws = np.zeros((40000, len(METHODS) - 1))
    rng = np.random.default_rng(307292)
    for group in diff:
        ix = rng.integers(N, size=(len(draws), N))
        draws += group[ix].mean(1) / len(FAMILIES)
    lo, hi = np.quantile(draws, [0.00625, 0.99375], axis=0)
    return {
        m: {"mean": diff[:, :, i].mean(), "low": lo[i], "high": hi[i], "pass": bool(lo[i] > 0)}
        for i, m in enumerate(METHODS[:-1])
    }


def summary(log, picks):
    lines = {c: i for i, c in enumerate(log, 1)}
    return {
        "comparisons": compare(log, picks),
        "selected": [
            {
                "seed": c.seed,
                "family": c.family,
                "chosen": lines[c],
                "search_lines": [i for p, i in lines.items() if p.seed == c.seed],
            }
            for c in picks
        ],
        "results": {
            stage: {
                k: describe(log, [c for c in rows if k == "all" or c.family == k])
                for k in ("all", *FAMILIES)
            }
            for stage, rows in [("attacked", picks), ("initial", [c for c in log if c.trial < 4])]
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=RESULTS)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    log, picks = verify(args.folder)
    if args.replay:
        from concurrent.futures import ProcessPoolExecutor

        from carry.study import trial

        with ProcessPoolExecutor(4) as pool:
            for c, r in zip(picks, pool.map(trial, picks), strict=True):
                insist(r == log[c], "replay mismatch")
    print(json.dumps(summary(log, picks), indent=2, allow_nan=False))
