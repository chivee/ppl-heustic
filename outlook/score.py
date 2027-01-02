"""Reconstruct the attack and score the original same-seed outcomes. NumPy only."""

import argparse
import json
from pathlib import Path

import numpy as np

from balance.score import audit as check_balance
from causes.contest import (
    CONTROLS,
    FAMILIES,
    LANES,
    METHODS,
    SIZE,
    TARGETS,
)
from causes.score import broken, describe, objective, paired, report, selections
from direct.score import insist
from inertia.score import check_record, outcome
from outlook.contest import ARMS, RESULTS, attack, check, read_key

ABLATIONS = tuple(ARMS)


def audit(c, arm, row, rows):
    r = row.copy()
    gate = r.pop("evidence")
    label = r.pop("opportunity")
    if gate is not None:
        insist(len(gate) == 2 and np.all(np.isfinite(gate)), "consistency readings")
        accepted = arm == "no_stability" or (gate[0] <= 7 and gate[1] <= 0.020)
        insist((r["trip"] == 210) == accepted and label is None, "route")
    else:
        insist(r["trip"] < 0, "missing evidence")
    allowed = {"ambiguous", "drop", "fold", "light", "other_light", "timing", "uncertain_timing"}
    insist(label is None or label in allowed, "unknown correction")
    if r["events"]:
        insist(label is not None and arm != "no_guard", "unjustified correction")
        early = r["events"][0][1] >= 14
        insist(
            early == (label in ("fold", "uncertain_timing")) and not (early and arm == "no_early"),
            "wrong program type",
        )
    elif label is not None:
        insist(r["declined"], "unrecorded veto")
    if arm in ("no_speed", "unchanged"):
        insist(r["choice"] == "stay", "target ablation")
    if arm == "short":
        insist(not r["posterior"], "load ablation")
    if arm == "no_route":
        insist(gate is None, "switch ablation")
    insist(r["choice"] in ("stay", "hold", "faster"), "unknown choice")
    # The existing validator checks the timing, observations and integrity
    # of both control branches. 'hold' occupies the cautious action slot.
    if r["choice"] == "hold":
        r["choice"] = "shorter"
    check_balance(c, "walker" if arm == "walker" else "variant", r, rows)
    if arm == "walker":
        return
    base = rows["walker"].copy()
    base.pop("observations")
    if base["trip"] < 0 and arm in ("short", "fixed_pitch", "unchanged", "no_grip", "no_speed"):
        insist(row == base, "unexpected change before route")
    if arm == "no_guard" and not base["events"]:
        insist(row == base, "guard changed untriggered episode")
    if arm == "no_early" and all(e[1] < 14 for e in base["events"]):
        insist(row == base, "unused early")
    if arm in ("no_grip", "unchanged") and base["choice"] == "stay":
        insist(row == base, "no adjustment")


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
            insist(14_000_000_000 <= root.seed < 14_500_000_000, "seed range")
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
    insist(len(records) == 104, "expected 104 historical cases")

    def read(name):
        return list(map(json.loads, (root / name).read_text().splitlines()))

    previous = read("stride/results/known.jsonl")
    lines = [v["line"] for v in read("stride/results/failures.jsonl")]
    more = json.loads((root / "loadguard/results/diagnostic.json").read_text())["reranked_lines"]
    for study, indices in (("stride", lines), ("loadguard", more)):
        rows = read(f"{study}/results/search.jsonl")
        previous.extend(rows[j - 1]["case"] for j in indices)
    previous.extend(read("balance/results/failures.jsonl"))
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
            ("loadguard", records[60:92]),
            ("balance", records[92:]),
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
        **{k: sum(r["choice"] == k for r in rows) for k in ("faster", "hold")},
    )


def result(log, paths, best, extra):
    chosen = {c for group in best.values() for c in group}
    tests = paired(log, best)
    passed = sum(v["pass"] and v["mean"] > 0 for group in tests.values() for v in group.values())
    first = [c for c in log if c.trial < 4]
    return {
        "means_ahead": sum(int(d["mean"] > 0) for g in tests.values() for d in g.values()),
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
