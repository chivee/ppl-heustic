"""Reconstruct the attack and score the original same-seed outcomes. NumPy only."""

import argparse
import json
from pathlib import Path

import numpy as np

from balance.contest import ARMS, RESULTS, attack, check, read_key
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

ABLATIONS = tuple(ARMS)


def audit(c, arm, row, rows):
    r = row.copy()
    obs = r.pop("observations", None)
    actual = {k: r[k] for k in ("steps", "score")}
    outcome(actual)
    steps = r["steps"]
    insist(
        set(r) == set(actual) | {"trip", "choice", "posterior", "events", "declined", "contact"},
        "telemetry",
    )
    trip = r["trip"]
    insist(trip == -1 or trip == 210 < steps, "gait switch")
    insist(
        type(r["posterior"]) is int and 0 <= r["posterior"] <= (steps - trip if trip >= 0 else 0),
        "load use",
    )
    events = r["events"]
    insist(
        len(events) <= 1 and type(r["declined"]) is bool and not (events and r["declined"]),
        "event count",
    )
    for t, k, q in events:
        insist(
            type(t) is int and 60 <= t <= 980 and t < steps and (trip < 0 or t < trip),
            "trigger timing",
        )
        insist(type(k) is int and 0 <= k < 16 and np.isfinite(q), "program")
        if k >= 14:
            insist(q > 7 and 160 <= t <= 900, "early trigger")
        else:
            insist(q > 17 or (q > 8 and k in (1, 3, 6)), "near trigger")
    if trip < 0 and not events:
        insist(actual == rows["median5"], "changed inactive baseline")
    choice = r["choice"]
    belief = r["contact"]
    if trip >= 0 and steps > 405:
        insist(choice in ("stay", "shorter", "faster"), "grip action")
        insist(
            len(belief) == 4
            and np.isfinite(belief[0])
            and all(0 <= v <= 1 for v in belief[1:])
            and abs(sum(belief[1:]) - 1) < 1e-12,
            "grip weights",
        )
    else:
        insist(choice == "stay" and belief is None, "premature adaptation")
    if arm == "walker" and c.trial < 4:
        switch = disturbance(c)[3] if c.family in EXTRA else None
        onset = switch["onset"] if switch else 0
        want = {str(t) for t in (104, onset + 100, onset + 250, 600, 999) if t < steps}
        insist(set(obs) == want, "sampling times")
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
    base.pop("observations")
    if arm == "no_route":
        insist(trip < 0, "route ablation")
    if arm == "no_guard":
        insist(not events, "guard ablation")
    if arm == "no_early":
        insist(all(e[1] < 14 for e in events), "early ablation")
    if arm == "short":
        insist(r["posterior"] == 0, "median ablation")
    if arm == "unchanged":
        insist(choice == "stay", "contact ablation")
    if base["trip"] < 0 and arm in ("no_route", "short", "fixed_pitch", "unchanged", "no_grip"):
        insist(r == base, "gait-only ablation before route")
    if arm == "no_guard" and not base["events"]:
        insist(actual == {k: base[k] for k in actual}, "guard changed untriggered episode")
    if arm == "no_early" and all(e[1] < 14 for e in base["events"]):
        insist(r == base, "unused early")
    if arm in ("no_grip", "unchanged") and base["choice"] == "stay":
        insist(r == base, "no adjustment")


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
            insist(13_500_000_000 <= root.seed < 14_000_000_000, "seed range")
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
        "nominal mismatch",
    )
    records = list(map(json.loads, (RESULTS / "known.jsonl").read_text().splitlines()))
    insist(len(records) == 92, "expected 92 historical cases")

    def read(name):
        return list(map(json.loads, (root / name).read_text().splitlines()))

    previous = read("stride/results/known.jsonl")
    lines = [v["line"] for v in read("stride/results/failures.jsonl")]
    more = json.loads((root / "loadguard/results/diagnostic.json").read_text())["reranked_lines"]
    for study, indices in (("stride", lines), ("loadguard", more)):
        rows = read(f"{study}/results/search.jsonl")
        previous.extend(rows[j - 1]["case"] for j in indices)
    for i, (r, c) in enumerate(zip(records, previous, strict=True)):
        insist(r["family"] == c["family"] and r["seed"] == c["seed"], "wrong historical case")
        if i < 19:
            insist(r["steps"] >= 900 and r["score"] >= 4000, "regression")
    return {
        name: {
            "n": len(g),
            "solved": sum(r["steps"] >= 900 and r["score"] >= 4000 for r in g),
            "full": sum(r["steps"] == 1000 for r in g),
        }
        for name, g in (
            ("six", records[:6]),
            ("four", records[6:10]),
            ("nine", records[10:19]),
            ("stride", records[19:60]),
            ("loadguard", records[60:]),
        )
    }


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
    return dict(
        phase=sum(r["trip"] >= 0 for r in rows),
        declined=sum(r["declined"] for r in rows),
        near=sum(bool(r["events"]) and r["events"][0][1] < 14 for r in rows),
        early=sum(bool(r["events"]) and r["events"][0][1] >= 14 for r in rows),
        **{k: sum(r["choice"] == k for r in rows) for k in ("faster", "shorter")},
    )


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
