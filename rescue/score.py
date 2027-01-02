"""Reconstruct the attack and score the original same-seed outcomes. NumPy only."""

import argparse
import json
from pathlib import Path

import numpy as np

from causes.contest import CONTROLS, FAMILIES, LANES, METHODS, SIZE, TARGETS
from causes.score import broken, describe, objective, paired, report, selections
from direct.score import insist
from inertia.score import check_record, outcome
from rescue.contest import ABLATIONS, RESULTS, attack, check, read_key


def audit(arm, r, rows):
    insist(
        set(r) == {"steps", "score", "first", "blend", "reduce", "grip", "alert", "peak"},
        "bad telemetry",
    )
    actual = {k: r[k] for k in ("steps", "score")}
    outcome(actual)
    steps = r["steps"]
    for k in ("blend", "reduce", "grip", "alert", "first"):
        insist(type(r[k]) is int, "bad counter")
    insist(
        0 <= r["grip"] <= r["blend"] and 0 <= r["reduce"] and r["blend"] + r["reduce"] < steps,
        "bad intervention count",
    )
    insist(r["alert"] == -1 or 80 < r["alert"] < steps, "bad alert")
    insist(0 <= r["peak"] <= 1 and (r["peak"] > 0.54) == (r["alert"] >= 0), "bad probability")
    pulse = arm != "no_pulse" and r["alert"] >= 0
    changed = pulse or r["blend"] + r["reduce"] > 0
    insist(-1 <= r["first"] < steps and (r["first"] >= 0) == changed, "bad first intervention")
    if not changed:
        insist(actual == rows["median5"], "changed the unmodified baseline")
    if pulse:
        insist(r["first"] <= r["alert"], "missed pulse")
    if arm == "walker":
        return
    base = rows["walker"]
    if arm == "no_mass":
        insist(r["blend"] == r["reduce"] == 0, "mass enabled")
        identical = base["blend"] == base["reduce"] == 0
    elif arm == "fixed_mix":
        insist(r["grip"] == 0, "conditioned mix active")
        identical = base["grip"] == 0
    else:
        insist(r["alert"] == base["alert"] and r["peak"] == base["peak"], "changed before pulse")
        identical = base["alert"] < 0
    if identical:
        insist(base == r, "ablation changed an inactive branch")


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
                audit("walker", rows["walker"], rows)
                yield rows

        log, paths, best = attack(key, read)
        insist(next(stream, None) is None, "unexpected trials")

    initial = [c for c in log if c.trial == 0]
    insist(len(initial) == len({c.seed for c in log}) == SIZE, "reused seed")
    touched = set()
    for name in TARGETS:
        for i, (root, path, pick) in enumerate(zip(initial, paths[name], best[name], strict=True)):
            insist(10_000_000_000 <= root.seed < 10_500_000_000, "seed range")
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
                audit(m, r, log[c])
            extra[c] = block["rows"]
    return log, paths, best, extra


def regression():
    root = RESULTS.parents[1]
    insist(
        (RESULTS / "nominal.csv").read_bytes()
        == (root / "inertia/results/nominal.csv").read_bytes(),
        "different nominal",
    )
    data = {"six": [], "four": []}
    past = (root / "causes/results/known.jsonl").read_text().splitlines()
    for old, now in zip(
        map(json.loads, past),
        map(json.loads, (RESULTS / "known.jsonl").read_text().splitlines()),
        strict=True,
    ):
        insist(
            old["seed"] == now["seed"] and now["steps"] >= 900 and now["score"] >= 4000,
            "old failure",
        )
        data[old["group"]].append(old["rows"] | {"causes": old["rows"]["walker"], "walker": now})
    return {k: describe(rows, (*METHODS, "release", "causes")) for k, rows in data.items()}


def effects(log, extra):
    tests = [("walker", m) for m in ABLATIONS] + [
        (m, "median5") for m in ("no_mass", "no_pulse", "walker")
    ]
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
    # Mutually exclusive groups on the realized path. No causal interpretation.
    groups = {}
    for c in cases:
        r = log[c]["walker"]
        key = (
            "+".join(
                k
                for k, on in [
                    ("reduce", r["reduce"]),
                    ("blend", r["blend"]),
                    ("pulse", r["alert"] >= 0),
                ]
                if on
            )
            or "none"
        )
        groups.setdefault(key, []).append(log[c])
    return {
        k: describe(rows)
        | {
            "blend_steps": sum(r["walker"]["blend"] for r in rows),
            "grip_steps": sum(r["walker"]["grip"] for r in rows),
            "reduce_steps": sum(r["walker"]["reduce"] for r in rows),
        }
        for k, rows in groups.items()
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
