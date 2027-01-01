"""Verify complete replay metadata, report all three simultaneous contrasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from response.study import (
    FAMILIES, LANES, REPEATS, ROOT, SEARCH, TEST, check, merit, read_key, run_case, schedule,
)


def verify(folder):
    check()
    key = read_key(folder / "key.txt")
    records = {}
    with (folder / "episodes.jsonl").open() as f:
        def evaluate(jobs):
            rows = []
            for case in jobs:
                block = json.loads(next(f))
                expected = asdict(case) | {"point": list(case.point)}
                if block["case"] != expected or case in records:
                    raise ValueError(f"unexpected case {case}")
                data = block["rows"]
                names = SEARCH if case.panel == "search" else TEST
                if set(data) != set(names) or not all(
                        np.isfinite(r["score"]) and 1 <= r["steps"] <= 1000
                        for r in data.values()):
                    raise ValueError(f"bad trial {case}")
                records[case] = data
                rows.append(data)
            return rows
        selected, fresh = schedule(key, evaluate)
        if next(f, None) is not None or len(records) != 576:
            raise ValueError("wrong trial count")
    if len({c.seed for c in selected+fresh}) != 240:
        raise ValueError("duplicate seed")
    return records, selected, fresh


def summary(cases, records):
    target = np.array([records[c]["full"]["score"] for c in cases])
    means = {}
    for method in records[cases[0]]:
        other = np.array([records[c][method]["score"] for c in cases])
        means[method] = dict(mean=float(other.mean()), complete=sum(
            records[c][method]["steps"] == 1000 for c in cases),
            wins_for_new=int((target > other).sum()), ties=int((target == other).sum()),
            losses_for_new=int((target < other).sum()))
    return dict(n=len(cases), methods=means, failures=sum(merit(records[c])[0] for c in cases))


def contrasts(fresh, records):
    others = ["raw", "threshold", "v040"]
    delta = np.array([[records[c]["full"]["score"] - records[c][m]["score"]
                       for m in others] for c in fresh])
    groups = delta.reshape(len(FAMILIES), LANES, REPEATS, len(others)).mean(axis=2)
    boot = np.zeros((40000, len(others)))
    rng = np.random.default_rng(5012027)
    for g in groups:
        boot += g[rng.integers(LANES, size=(len(boot), LANES))].mean(axis=1) / len(groups)
    lo, hi = np.quantile(boot, [.05/6, 1-.05/6], axis=0)
    return {m: dict(mean=float(delta[:, i].mean()), lo=float(lo[i]), hi=float(hi[i]),
                    better_groups=int((groups[:, :, i] > 0).sum()))
            for i, m in enumerate(others)}


def report(folder, replay=False):
    records, selected, fresh = verify(folder)
    stats = contrasts(fresh, records)
    out = dict(episodes=sum(len(r) for r in records.values()), contrasts=stats,
               passes_all_return_tests=all(s["lo"] > 0 for s in stats.values()))
    for label, cases in (("selected", selected), ("fresh", fresh)):
        out[label] = dict(overall=summary(cases, records), by_family={
            f: summary([c for c in cases if c.family == f], records) for f in FAMILIES})
    bad = [c for c in fresh if merit(records[c])[0]]
    out["failures"] = [dict(family=c.family, seed=c.seed, lane=c.lane, trial=c.trial,
                            rows=records[c]) for c in bad]
    if replay:
        with ProcessPoolExecutor(4) as pool:
            for case, rows in zip(bad, pool.map(run_case, bad), strict=True):
                if rows != records[case]:
                    raise ValueError(f"replay mismatch {case}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "results")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.replay), indent=2, allow_nan=False))
