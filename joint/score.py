"""Verify all proposals then use only original scores, keeping falls and ties."""

import argparse
import json
from pathlib import Path

import numpy as np

from direct.score import insist
from inertia.score import check_record, outcome
from joint.study import FAMILIES, METHODS, RESULTS, N, check, read_key, search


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
                for m in METHODS[3:]:
                    n = r[m]["uses"]
                    insist(type(n) is int and 0 <= n <= max(r[m]["steps"] - 80, 0), "bad use count")
                    for k in ("before", "after"):
                        errors = np.asarray(r[m][k])
                        insist(
                            errors.shape == (2,)
                            and np.all(np.isfinite(errors))
                            and np.all(errors >= 0),
                            "invalid errors",
                        )
                        if not n:
                            insist(not errors.any(), "invalid unused sample")
                yield r

        log, picks = search(key, load)
        insist(next(f, None) is None, "extra observations")
    insist(len({c.seed for c in log}) == len(picks) == N * len(FAMILIES), "repeated seed")
    for c in picks:
        path = [p for p in log if p.seed == c.seed]
        insist([p.trial for p in path] == list(range(8)), "budget changed")
        insist(
            c == min(path, key=lambda p: log[p]["joint"]["score"] - log[p]["median5"]["score"]),
            "wrong pick",
        )
    insist(all(9_000_000_000 <= c.seed < 9_500_000_000 for c in log), "wrong seed range")
    return log, picks


def errors(log, cases, m):
    frames = sum(log[c][m]["uses"] for c in cases)
    return {
        "frames": frames,
        **{
            k: (np.sum([log[c][m][k] for c in cases], axis=0) / frames).tolist() if frames else None
            for k in ("before", "after")
        },
    }


def describe(log, cases):
    values = np.array([[log[c][m]["score"] for m in METHODS] for c in cases])
    return {
        "n": len(cases),
        "means": dict(zip(METHODS, values.mean(axis=0), strict=True)),
        "full": {m: sum(log[c][m]["steps"] == 1000 for c in cases) for m in METHODS},
        "wins": {m: int(np.sum(values[:, -1] > values[:, i])) for i, m in enumerate(METHODS[:-1])},
        "wins_all": int(np.sum(values[:, -1] > np.max(values[:, :-2], axis=1))),
        "ties": {m: int(np.sum(values[:, -1] == values[:, i])) for i, m in enumerate(METHODS[:-1])},
        "uses": sum(log[c]["joint"]["uses"] > 0 for c in cases),
        "errors": {m: errors(log, cases, m) for m in METHODS[3:]},
    }


def compare(log, cases, repeats=1):
    diff = (
        np.array(
            [[log[c]["joint"]["score"] - log[c][m]["score"] for m in METHODS[:-1]] for c in cases]
        )
        .reshape(len(FAMILIES), N, repeats, -1)
        .mean(2)
    )
    draws = np.zeros((40000, len(METHODS) - 1))
    rng = np.random.default_rng(437021)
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
        "initial_comparisons": compare(log, [c for c in log if c.trial < 4], 4),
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

        from joint.study import trial

        with ProcessPoolExecutor(4) as pool:
            for c, r in zip(picks, pool.map(trial, picks), strict=True):
                insist(r == log[c], "replay mismatch")
    print(json.dumps(summary(log, picks), indent=2, allow_nan=False))
