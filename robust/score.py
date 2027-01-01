"""Reconstruct all adaptive search choices from the commitment before scoring."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from robust.challenge import BASELINES, BUDGET, FAMILIES, LANES, REPEATS, SEARCH, TEST
from robust.challenge import merit, tournament
from robust.run import ROOT, check_files, check_key

RESULTS = ROOT / "robust/results"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def nominal():
    with (ROOT / "blind/results/nominal.csv").open() as f:
        ref = [r for r in csv.DictReader(f) if r["method"] == "raw"]
    with (RESULTS / "nominal.csv").open() as f:
        data = list(csv.DictReader(f))
    matches = 0
    for seed, a, b in zip(range(60040000, 60040256), ref, data, strict=True):
        require(seed == int(a["seed"]) == int(b["seed"]), "wrong nominal seed")
        match = all(a[k] == b[k] for k in ("return", "steps", "outcome"))
        require(match == bool(int(b["match"])), "inconsistent nominal match flag")
        matches += match
    return dict(matches=matches, mean=float(np.mean([float(r["return"]) for r in data])))


def verify(folder=RESULTS):
    check_files()
    key = check_key((folder / "key.txt").read_text().strip())
    seen = {}
    with (folder / "episodes.jsonl").open() as stream:
        def read(cases):
            rows = []
            for c in cases:
                line = next(stream, None)
                require(line is not None, "short tournament")
                record = json.loads(line)
                expected = asdict(c) | {"point": list(c.point)}
                require(record["case"] == expected and c not in seen, f"case mismatch {c}")
                data = record["rows"]
                names = SEARCH if c.panel == "search" else TEST
                require(set(names) == set(data), f"policy mismatch {c}")
                for r in data.values():
                    require(np.isfinite(r["score"]) and type(r["steps"]) is int and
                            1 <= r["steps"] <= 1000, f"bad outcome {c}")
                seen[c] = data
                rows.append(data)
            return rows
        chosen, fresh = tournament(key, read)
        require(next(stream, None) is None, "extra records")
    require(len({c.seed for c in chosen+fresh}) == len(chosen+fresh), "duplicate seeds")
    require(len(seen) == len(FAMILIES)*LANES*(sum(BUDGET)+REPEATS), "case count")
    return seen, chosen, fresh


def paired(scores):
    """Rows in generation order: family, lane, repeat. Draw whole lanes together."""
    methods = [m for m in TEST if m != "full"]
    d = np.array([[r["full"]["score"] - r[m]["score"] for m in methods] for r in scores])
    groups = d.reshape(len(FAMILIES), LANES, REPEATS, -1).mean(axis=2)
    rng = np.random.default_rng(4042027)
    boot = np.zeros((40_000, len(methods)))
    for g in groups:
        draws = rng.integers(LANES, size=(len(boot), LANES))
        boot += g[draws].mean(axis=1) / len(groups)
    se = np.sqrt(groups.var(axis=1, ddof=1).sum(axis=0) / LANES) / len(groups)
    result = {}
    for i, m in enumerate(methods):
        alpha = .025 if m in BASELINES else .05
        lo, hi = np.quantile(boot[:, i], [alpha/2, 1-alpha/2])
        result[m] = dict(primary=m in BASELINES, delta=float(d[:, i].mean()),
                         level=1-alpha, lower=float(lo), upper=float(hi), se=float(se[i]),
                         better_groups=int((groups[:, :, i] > 0).sum()))
    return result


def summary(cases, seen):
    scores = np.array([seen[c]["full"]["score"] for c in cases])
    methods = {}
    for m in seen[cases[0]]:
        values = np.array([seen[c][m]["score"] for c in cases])
        methods[m] = dict(mean=float(values.mean()), complete=sum(
            seen[c][m]["steps"] == 1000 for c in cases),
            full_wins=int((scores > values).sum()), ties=int((scores == values).sum()),
            full_losses=int((scores < values).sum()))
    return dict(n=len(cases), breaks=sum(merit(seen[c])[0] for c in cases), methods=methods)


def breakdown(cases, seen):
    return dict(overall=summary(cases, seen), by_family={
        f: summary([c for c in cases if c.family == f], seen) for f in FAMILIES})


def report(folder=RESULTS):
    seen, chosen, fresh = verify(folder)
    clean = nominal()
    contrasts = paired([seen[c] for c in fresh])
    broken = [c for c in fresh if merit(seen[c])[0]]
    discoveries = {(c.family, c.lane) for c in chosen if merit(seen[c])[0]}
    repeated = {(c.family, c.lane) for c in broken}
    return dict(nominal=clean, episodes=sum(map(len, seen.values())),
                search_points=len(seen)-len(fresh), selected=breakdown(chosen, seen),
                fresh=breakdown(fresh, seen), contrasts=contrasts,
                passed=clean["matches"] == 256 and all(contrasts[m]["lower"] > 0
                                                       for m in BASELINES),
                profiles_with_fresh_break=len(repeated),
                profiles_broken_both_times=len(discoveries & repeated),
                failures=[dict(family=c.family, lane=c.lane, trial=c.trial,
                               seed=c.seed, rows=seen[c]) for c in broken])


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    print(json.dumps(report(folder), indent=2, allow_nan=False))
