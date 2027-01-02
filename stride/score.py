"""Reconstruct the attack and score the original same-seed outcomes. NumPy only."""

import argparse
import json
from pathlib import Path

import numpy as np

from causes.contest import (
    CONTROLS,
    EXTRA,
    FAMILIES,
    LANES,
    METHODS,
    SIZE,
    TARGETS,
    disturbance,
)
from causes.score import broken, describe, objective, paired, report, selections
from direct.score import insist
from inertia.score import check_record, outcome
from stride.contest import ARMS, RESULTS, attack, check, read_key

ABLATIONS = tuple(ARMS)


def audit(c, arm, row, rows):
    r = row.copy()
    obs = r.pop("observations", None)
    actual = {k: r[k] for k in ("steps", "score")}
    outcome(actual)
    steps = r["steps"]
    counters = {"trip", "mixture", "blend", "discount", "conflict", "posterior"}
    insist(set(r) == set(actual) | counters, "telemetry")
    for k in counters:
        insist(type(r[k]) is int and (k == "trip" or 0 <= r[k] <= steps), "counter")
    trip = r["trip"]
    insist(trip == -1 or 265 <= trip < steps, "invalid phase start")
    insist(r["posterior"] <= (steps - trip if trip >= 0 else 0), "posterior before switching")
    insist(r["discount"] + r["conflict"] <= r["blend"] < steps, "blend count")
    insist(r["mixture"] <= min(158, max(0, steps - 2)), "startup count")
    if trip < 0 and r["mixture"] == r["blend"] == 0:
        insist(actual == rows["median5"], "changed inactive baseline")
    if arm == "walker" and c.trial < 4:
        switch = disturbance(c)[3] if c.family in EXTRA else None
        onset = switch["onset"] if switch else 0
        expect = {str(t) for t in (104, onset + 100, onset + 250, 600, 999) if t < steps}
        insist(set(obs) == expect, "sampling times")
        for t, values in obs.items():
            insist(len(values) == 11 and np.all(np.isfinite(values)), "readings")
            med, m, sd, g, pressure, _, _, lag, noise, _, loss = values
            insist(0.76 <= med <= 1.24 and 0.75999 <= m <= 1.24001 and 0 <= sd <= 0.241, "load")
            insist(0.75 <= g <= 1.25 and 0.75 <= pressure <= 1.25, "surface")
            insist(0 < lag < 1 and 0 <= noise <= 0.091, "sensor")
            insist(loss >= 0 if 0 <= trip <= int(t) else loss == -1, "phase clock")
    else:
        insist(obs is None, "extra measurements")
    if arm == "walker":
        return
    base = rows["walker"].copy()
    del base["observations"]
    if arm == "short":
        insist(r["blend"] == r["posterior"] == 0, "load active")
    elif arm == "no_phase":
        insist(trip == -1, "phase active")
    elif arm == "fixed_mix":
        insist(r["discount"] == 0, "discount active")
    elif arm == "no_lag_mix":
        insist(r["mixture"] == 0 and (trip < 0 or trip >= 300), "timing active")
    if (
        (arm in ("no_phase", "fixed_pitch", "no_lqr") and base["trip"] < 0)
        or (arm == "fixed_mix" and base["discount"] == 0)
        or (
            arm == "no_lag_mix"
            and base["mixture"] == 0
            and (base["trip"] < 0 or base["trip"] >= 300)
        )
        or (arm == "short" and base["blend"] == base["posterior"] == 0)
    ):
        insist(r == base, "inactive ablation changed trajectory")


def verify(folder=RESULTS):
    check()
    key = read_key(folder / "seed.txt")
    with (folder / "search.jsonl").open() as stream:

        def read(cases):
            for c in cases:
                item = json.loads(next(stream))
                check_record(c, item)
                rows = item["rows"]
                insist(set(rows) == set(METHODS), "missing control")
                for m in CONTROLS:
                    outcome(rows[m])
                audit(c, "walker", rows["walker"], rows)
                yield rows

        log, paths, best = attack(key, read)
        insist(next(stream, None) is None, "unexpected trials")

    initial = [c for c in log if c.trial == 0]
    insist(len(initial) == len({c.seed for c in log}) == SIZE, "reused seed")
    touched = set()
    for name in TARGETS:
        for i, (root, path, pick) in enumerate(zip(initial, paths[name], best[name], strict=True)):
            insist(11_500_000_000 <= root.seed < 12_000_000_000, "seed range")
            insist((root.family, root.lane) == (FAMILIES[i // LANES], i % LANES), "lane order")
            insist([c.trial for c in path] == list(range(8)), "budget")
            insist(
                all(
                    (c.seed, c.family, c.lane) == (root.seed, root.family, root.lane) for c in path
                ),
                "mixed lane",
            )
            insist(path[:4] == paths["break"][i][:4], "different proposals")
            insist(pick == max(path, key=lambda c: objective(log[c], name)), "wrong selection")
            touched.update(path)
    insist(touched == set(log), "orphan evaluation")
    extra = {}
    with (folder / "ablation.jsonl").open() as stream:
        for c, line in zip(initial, stream, strict=True):
            block = json.loads(line)
            check_record(c, block)
            insist(set(block["rows"]) == set(ABLATIONS), "missing ablation")
            for m, r in block["rows"].items():
                audit(c, m, r, log[c])
            extra[c] = block["rows"]
    return log, paths, best, extra


def regression():
    root = RESULTS.parents[1]
    insist(
        (RESULTS / "nominal.csv").read_bytes()
        == (root / "inertia/results/nominal.csv").read_bytes(),
        "different nominal",
    )

    def records(name):
        return list(map(json.loads, (root / name).read_text().splitlines()))

    known = records("stride/results/known.jsonl")
    previous = records("causes/results/known.jsonl") + records("rescue/results/failures.jsonl")
    old = records("rescue/results/known.jsonl")
    groups = {"six": [], "four": [], "nine": []}
    insist(len(known) == 19, "wrong regression count")
    for i, (r, b) in enumerate(zip(known, previous, strict=True)):
        insist(
            r["seed"] == b["seed"]
            and r["family"] == b["family"]
            and r["steps"] >= 900
            and r["score"] >= 4000,
            "regression",
        )
        base = old[i] if i < 10 else b["rows"]["walker"]
        groups[b.get("group", "nine")].append(b["rows"] | {"rescue": base, "walker": r})
    return {k: describe(g, (*METHODS, "rescue")) for k, g in groups.items()}


def effects(log, extra):
    tests = [("walker", m) for m in ABLATIONS] + [("walker", "median5")]
    pairs = [log[c] | row for c, row in extra.items()]
    diffs = np.array([[r[a]["score"] - r[b]["score"] for a, b in tests] for r in pairs])
    groups = diffs.reshape(len(FAMILIES), LANES, -1)
    rng = np.random.default_rng(4301)
    sims = np.zeros((20000, len(tests)))
    for group in groups:
        sims += group[rng.integers(LANES, size=(len(sims), LANES))].mean(1) / len(groups)
    low, high = np.quantile(sims, [0.025, 0.975], axis=0)
    return {
        a + " minus " + b: {
            "mean": d.mean(),
            "low": low[j],
            "high": high[j],
            "wins": int((d > 0).sum()),
            "ties": int((d == 0).sum()),
            "losses": int((d < 0).sum()),
            "by_family": dict(zip(FAMILIES, groups[:, :, j].mean(1), strict=True)),
        }
        for j, ((a, b), d) in enumerate(zip(tests, diffs.T, strict=True))
    }


def interventions(log, cases):
    rows = [log[c]["walker"] for c in cases]
    return {
        k: {"episodes": sum(r[k] > 0 for r in rows), "steps": sum(r[k] for r in rows)}
        for k in ("mixture", "blend", "discount", "conflict", "posterior")
    } | {
        "phase": sum(r["trip"] >= 0 for r in rows),
        "advanced": sum(0 <= r["trip"] < 300 for r in rows),
        "early_stop": sum(r["steps"] < 300 for r in rows),
    }


def result(log, paths, best, extra):
    chosen = {c for group in best.values() for c in group}
    tests = paired(log, best)
    passed = sum(v["pass"] and v["mean"] > 0 for group in tests.values() for v in group.values())
    first = [c for c in log if c.trial < 4]
    return {
        "passed": int(passed),
        "success": bool(passed == len(TARGETS) * len(CONTROLS)),
        "regression": regression(),
        "pairs": tests,
        "targets": {name: report(log, cases) for name, cases in best.items()},
        "first_four": report(log, first),
        "effects": effects(log, extra),
        "initial": describe([log[c] | row for c, row in extra.items()], (*METHODS, *ABLATIONS)),
        "interventions": {
            name: interventions(log, cs) for name, cs in (best | {"first_four": first}).items()
        },
        "search_points": len(log),
        "episodes": len(log) * len(METHODS) + len(extra) * len(ABLATIONS),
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
