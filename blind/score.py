"""Verify the search against the committed key, then score the two unseen panels."""
from dataclasses import asdict
from pathlib import Path
import csv
import json
import sys

import numpy as np

from blind.challenge import (
    BUDGET, FAMILIES, LANES, METHODS, RANDOM_N, REPEATS, TARGETS, design, holdout,
    rank, search, solved,
)
from blind.run import ROOT, check_files, digest

PRIMARY = ("raw", "threshold", "fixed")
DRAWS = 40_000


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify(path):
    """Check every proposed point, held-out seed and policy. No dropped trials."""
    check_files()
    token = (path / "key.txt").read_text().strip()
    require(digest(token) == (ROOT / "blind/key.sha256").read_text().strip(),
            "seed commitment mismatch")
    key = int(token, 16)
    random, bases, repeats = design(key)
    with (path / "episodes.jsonl").open() as stream:
        records = [json.loads(line) for line in stream]
    cursor = iter(records)
    seen = {}
    n = 0

    def read(cases):
        nonlocal n
        results = []
        for case in cases:
            record = next(cursor, None)
            expected = asdict(case) | dict(point=list(case.point))
            require(record is not None and record["case"] == expected,
                    f"missing or unexpected case {case}")
            rows = record["rows"]
            names = TARGETS if case.panel == "search" else METHODS
            require(set(rows) == set(names), f"wrong policies for {case}")
            for name, r in rows.items():
                require(np.isfinite(r["score"]) and 1 <= r["steps"] <= 1000 and
                        0 <= r["filtered"] < r["steps"] and
                        0 <= r["dropped"] < r["steps"], f"invalid {name} episode {case}")
                n += 1
            seen[case] = rows
            results.append(rows)
        return results

    winners = search(key, bases, read)
    attacks = holdout(winners, repeats)
    read(attacks)
    read(random)
    require(next(cursor, None) is None and len(records) == len(seen), "duplicate/extra case")
    require(len({c.seed for c in bases+attacks+random}) == len(bases+attacks+random),
            "seed reused across panels or profiles")
    return seen, winners, attacks, random, n


def summarize(rows):
    release = np.array([r["release"]["score"] for r in rows])
    summary = {}
    for m in METHODS:
        val = np.array([r[m]["score"] for r in rows])
        length = np.array([r[m]["steps"] for r in rows])
        summary[m] = dict(mean=float(val.mean()), mean_steps=float(length.mean()),
                          full_length=int((length == 1000).sum()),
                          wins_vs_release=int((val > release).sum()),
                          ties=int((val == release).sum()),
                          losses_vs_release=int((val < release).sum()))
    return dict(n=len(rows), methods=summary)


def paired(rows, rng, n_groups, repeats):
    """Stratified paired cluster bootstrap. Three fixed contrasts per panel."""
    delta = np.array([[r["release"]["score"] - r[m]["score"] for m in PRIMARY]
                      for r in rows])
    groups = delta.reshape(-1, n_groups, repeats, len(PRIMARY)).mean(axis=2)
    strata = len(groups)
    boot = np.zeros((DRAWS, len(PRIMARY)))
    for g in groups:
        for start in range(0, DRAWS, 1000):
            draws = rng.integers(n_groups, size=(1000, n_groups))
            boot[start:start+1000] += g[draws].mean(axis=1) / strata
    tail = .05 / (2 * 6)
    lo, hi = np.quantile(boot, [tail, 1-tail], axis=0)
    se = np.sqrt(groups.var(axis=1, ddof=1).sum(axis=0) / n_groups) / strata
    return {m: dict(delta=float(delta[:, i].mean()), lo=float(lo[i]), hi=float(hi[i]),
                    se=float(se[i]), pass_lower_bound=bool(lo[i] > 0))
            for i, m in enumerate(PRIMARY)}


def by_family(cases, seen):
    return {family: summarize([seen[c] for c in cases if c.family == family])
            for family in FAMILIES}


def breakdown(winners, attacks, seen):
    results = {}
    for m in TARGETS:
        trials = [c for c in attacks if c.target == m]
        selected = [c for c in winners if c.target == m]
        valid = [c for c in trials if rank(seen[c], m)[0]]
        extra = [c for c in trials if seen[c][m]["steps"] < 500 and solved(seen[c]["predict"])]
        results[m] = dict(
            searches=len(selected),
            discovered=sum(rank(seen[c], m)[0] for c in selected),
            fresh_trials=len(trials), fresh_breaks=len(valid),
            profiles_with_break=len({(c.family, c.lane) for c in valid}),
            predict_witness=len(extra),
            breaks_also_solved_by_predict=len(set(valid) & set(extra)),
            targeted=summarize([seen[c] for c in trials]),
            by_family=by_family(trials, seen),
            fresh_examples=[asdict(c) for c in valid],
        )
    return results


def nominal():
    with (ROOT / "blind/results/nominal.csv").open() as f:
        data = list(csv.DictReader(f))
    require(len(data) == 512, "nominal count")
    raw, release = data[:256], data[256:]
    for i, (a, b) in enumerate(zip(raw, release, strict=True)):
        require(a["method"] == "raw" and b["method"] == "release" and
                int(a["seed"]) == int(b["seed"]) == 60040000+i, "nominal order")
    return dict(raw=float(np.mean([float(r["return"]) for r in raw])),
                release=float(np.mean([float(r["return"]) for r in release])),
                identical=sum(a | dict(method="release") == b for a, b in zip(raw, release)))


def report(path):
    seen, winners, attacks, random, total = verify(path)
    out = dict(nominal=nominal(), episodes=total, search_points=len(winners)*sum(BUDGET))
    rng = np.random.default_rng(20270101)
    for label, cases, size, repeats in (
            ("random", random, RANDOM_N, 1), ("attack", attacks, LANES, REPEATS)):
        rows = [seen[c] for c in cases]
        counts = [r["release"] for r in rows]
        out[label] = dict(
            overall=summarize(rows), by_family=by_family(cases, seen),
            paired=paired(rows, rng, size, repeats),
            steps=sum(r["steps"] for r in counts),
            steps_filtered=sum(r["filtered"] for r in counts),
            steps_discarded=sum(r["dropped"] for r in counts),
            episodes_discarded=sum(r["dropped"] > 0 for r in counts),
        )
    out["attacks_by_target"] = breakdown(winners, attacks, seen)
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "blind/results"
    print(json.dumps(report(folder), indent=2, allow_nan=False))
