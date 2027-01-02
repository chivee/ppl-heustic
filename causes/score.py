"""Reconstruct attack paths and score the original rollouts. Requires only NumPy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from causes.contest import (
    CONTROLS,
    EXTRA,
    FAMILIES,
    LANES,
    METHODS,
    PREVIOUS,
    SIZE,
    TARGETS,
    disturbance,
    tournament,
)
from causes.run import RESULTS, locked, read_key
from direct.score import insist
from inertia.score import check_record, outcome

DIAGNOSTIC = ("release", "no_grip", "no_tilt", "no_relax", "no_fast")


def broken(rows):
    return rows["walker"]["steps"] < 500 and any(
        rows[m]["steps"] >= 900 and rows[m]["score"] >= 4000 for m in CONTROLS
    )


def objective(rows, name):
    raw, threshold, median, actor = [rows[m]["score"] for m in METHODS]
    regret = max(raw, threshold, median) - actor
    return {
        "break": (broken(rows), regret),
        "stronger": regret,
        "raw": raw - actor,
        "threshold": threshold - actor,
        "median5": median - actor,
        "lowest": -actor,
    }[name]


def check_measurements(c, r):
    insist(set(r) == {"steps", "score", "relaxed", "measurements"}, "wrong trace fields")
    outcome({k: r[k] for k in ("steps", "score")})
    switch = disturbance(c)[3] if c.family in EXTRA else None
    onset = switch["onset"] if switch else 0
    labels = {str(t) for t in (104, onset + 100, onset + 250, 600, 999) if t < r["steps"]}
    insist(set(r["measurements"]) == labels, "wrong timestamps")
    insist(type(r["relaxed"]) is int and 0 <= r["relaxed"] <= r["steps"], "bad control count")
    for m, sd, g, running, bias in r["measurements"].values():
        insist(0.75999 <= m <= 1.24001 and 0 <= sd <= 0.241, "invalid posterior")
        insist(
            0.75 <= g <= 1.25 and 0.75 <= running <= 1.25 and abs(bias) < 0.15, "invalid estimate"
        )


def verify(folder=RESULTS):
    locked()
    key = read_key(folder / "seed.txt")
    with (folder / "search.jsonl").open() as stream:

        def read(cases):
            for c in cases:
                item = json.loads(next(stream))
                check_record(c, item)
                rows = item["rows"]
                insist(set(rows) == set(METHODS), "missing control")
                for m, r in rows.items():
                    if m == "walker" and c.trial < 4:
                        check_measurements(c, r)
                    else:
                        outcome(r)
                yield rows

        log, paths, best = tournament(key, read)
        insist(next(stream, None) is None, "unexpected trials")

    initial = [c for c in log if c.trial == 0]
    insist(len(initial) == len({c.seed for c in log}) == SIZE, "reused seed")
    touched = set()
    for name in TARGETS:
        for root, path, pick in zip(initial, paths[name], best[name], strict=True):
            insist([c.trial for c in path] == list(range(8)), "budget")
            insist(
                all(
                    (c.seed, c.family, c.lane) == (root.seed, root.family, root.lane) for c in path
                ),
                "mixed lane",
            )
            insist(
                path[:4] == paths["break"][FAMILIES.index(root.family) * LANES + root.lane][:4],
                "different proposals",
            )
            insist(pick == max(path, key=lambda c: objective(log[c], name)), "wrong selection")
            touched.update(path)
    insist(touched == set(log), "orphan evaluation")
    extra = {}
    with (folder / "controls.jsonl").open() as stream:
        for c, line in zip(initial, stream, strict=True):
            block = json.loads(line)
            check_record(c, block)
            insist(set(block["rows"]) == set(DIAGNOSTIC), "missing diagnostic")
            for r in block["rows"].values():
                outcome(r)
            extra[c] = block["rows"]
    return log, paths, best, extra


def paired(log, best):
    # The vector for one seed contains all 6 x 3 differences. Preserve it.
    deltas = np.array(
        [
            [[log[c]["walker"]["score"] - log[c][m]["score"] for m in CONTROLS] for c in best[t]]
            for t in TARGETS
        ]
    )
    groups = deltas.transpose(1, 0, 2).reshape(len(FAMILIES), LANES, -1)
    rng = np.random.default_rng(854221)
    draws = np.zeros((50000, groups.shape[2]))
    for group in groups:
        ix = rng.integers(LANES, size=(len(draws), LANES))
        for i in range(0, len(draws), 1000):
            draws[i : i + 1000] += group[ix[i : i + 1000]].mean(axis=1) / len(FAMILIES)
    alpha = 0.05 / (2 * draws.shape[1])
    low, high = np.quantile(draws, [alpha, 1 - alpha], axis=0)
    mean = groups.mean(axis=(0, 1))
    results = {n: {} for n in TARGETS}
    for i, (t, m) in enumerate((t, m) for t in TARGETS for m in CONTROLS):
        results[t][m] = {"mean": mean[i], "low": low[i], "high": high[i], "pass": bool(low[i] > 0)}
    return results


def describe(rows, methods=METHODS):
    score = np.array([[r[m]["score"] for m in methods] for r in rows])
    w = score[:, methods.index("walker")]
    return {
        "n": len(rows),
        "mean": dict(zip(methods, score.mean(0), strict=True)),
        "full": {m: sum(r[m]["steps"] == 1000 for r in rows) for m in methods},
        "wins": {m: int(np.sum(w > score[:, j])) for j, m in enumerate(methods) if m != "walker"},
        "ties": {m: int(np.sum(w == score[:, j])) for j, m in enumerate(methods) if m != "walker"},
        "wins_all": sum(all(r["walker"]["score"] > r[m]["score"] for m in CONTROLS) for r in rows),
        "broken": sum(map(broken, rows)),
        "minimum": float(w.min()),
    }


def report(log, cases):
    return {
        label: describe([log[c] for c in cases if c.family in group])
        for label, group in [
            ("all", FAMILIES),
            ("previous", PREVIOUS),
            ("added", EXTRA),
            *((f, (f,)) for f in FAMILIES),
        ]
    }


def selections(log, paths, best):
    lines = {c: i for i, c in enumerate(log, 1)}
    for t in TARGETS:
        for c, path in zip(best[t], paths[t], strict=True):
            yield {
                "target": t,
                "family": c.family,
                "lane": c.lane,
                "seed": c.seed,
                "search_lines": [lines[x] for x in path],
                "chosen": lines[c],
                "broken": broken(log[c]),
                "rows": {m: {k: log[c][m][k] for k in ("steps", "score")} for m in METHODS},
            }


def regression():
    reference = RESULTS.parents[1] / "inertia/results/nominal.csv"
    with (RESULTS / "nominal.csv").open() as f:
        nominal = list(csv.DictReader(f))
    insist(len(nominal) == 256 and all(int(r["match"]) for r in nominal), "nominal mismatch")
    insist((RESULTS / "nominal.csv").read_bytes() == reference.read_bytes(), "different nominal")
    known = [json.loads(line) for line in (RESULTS / "known.jsonl").read_text().splitlines()]
    previous = [
        json.loads(line)
        for line in (RESULTS.parents[1] / "estimator/results/development.jsonl")
        .read_text()
        .splitlines()
    ]
    for old, r in zip(previous, known, strict=True):
        insist(old["spec"]["seed"] == r["seed"] and r["group"] == old["origin"], "different seed")
        insist(r["rows"]["release"] == old["rows"]["adaptive"], "changed release")
        insist(r["rows"]["median5"] == old["rows"]["median5"], "changed median")
        insist(
            r["rows"]["walker"]["steps"] >= 900 and r["rows"]["walker"]["score"] >= 4000,
            "known failure",
        )
    return {
        k: describe([r["rows"] for r in known if r["group"] == k], (*METHODS, *DIAGNOSTIC))
        for k in ("six", "four")
    }


def result(log, paths, best, extra):
    chosen = {c for group in best.values() for c in group}
    tests = paired(log, best)
    passed = sum(v["pass"] for group in tests.values() for v in group.values())
    return {
        "passed": passed,
        "success": passed == len(METHODS[:-1]) * len(TARGETS),
        "regression": regression(),
        "pairs": tests,
        "targets": {name: report(log, cases) for name, cases in best.items()},
        "first_four": report(log, [c for c in log if c.trial < 4]),
        "controls": {
            label: describe(
                [log[c] | row for c, row in extra.items() if c.family in group],
                (*METHODS, *DIAGNOSTIC),
            )
            for label, group in [
                ("all", FAMILIES),
                ("previous", PREVIOUS),
                ("added", EXTRA),
                *((f, (f,)) for f in FAMILIES),
            ]
        },
        "search_points": len(log),
        "episodes": len(log) * len(METHODS) + len(extra) * len(DIAGNOSTIC),
        "selections": sum(map(len, best.values())),
        "unique": len(chosen),
        "failures": [i for i, c in enumerate(log, 1) if c in chosen and broken(log[c])],
        "same_paths": [
            [a, b] for i, a in enumerate(TARGETS) for b in TARGETS[:i] if paths[a] == paths[b]
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=RESULTS)
    p.add_argument("--selections", action="store_true")
    args = p.parse_args()
    data = verify(args.folder)
    if args.selections:
        for row in selections(*data[:3]):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))
    else:
        print(json.dumps(result(*data), indent=2, allow_nan=False))
