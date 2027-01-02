"""Reconstruct the attack and score the original same-seed outcomes. NumPy only."""

import argparse
import json
from pathlib import Path

import numpy as np

from balance.score import audit as check_balance
from cadence.contest import ARMS, RESULTS, attack, check, read_key
from cadence.model import LOG_THREE, MIN_FRAMES, timing
from causes.contest import (
    CONTROLS,
    FAMILIES,
    LANES,
    METHODS,
    SIZE,
    TARGETS,
)
from causes.score import broken, describe, objective, report, selections
from direct.score import insist
from inertia.score import check_record, outcome
from outlook.score import interventions

ABLATIONS = tuple(ARMS)


def audit(c, arm, row, rows):
    r = row.copy()
    for item in (
        "corrected",
        "opening",
        "applied",
        "projected",
        "fit",
        "trend",
        "timing",
        "bins",
        "support",
        "opportunity",
        "evidence",
    ):
        r.pop(item, None)
    validated = r.copy()
    insist(validated["choice"] in ("hold", "stay", "faster"), "speed")
    if validated["choice"] == "hold":
        validated["choice"] = "shorter"
    check_balance(c, "walker" if arm == "walker" else "variant", validated, rows)
    gate = row["evidence"]
    fit = row["fit"]
    label = row["opportunity"]
    stats = row["timing"]
    trend = row["trend"]
    bins = row["bins"]
    if stats is not None:
        insist(
            len(bins) == 4
            and all(type(k) is int and k >= 0 for k in bins)
            and sum(bins) <= max(0, r["steps"] - 2),
            "response counts",
        )
        insist(
            np.allclose(timing(np.array(bins)), stats, rtol=0, atol=1e-10), "alignment posterior"
        )
    else:
        insist(bins is None, "missing posterior")
    if trend is not None:
        insist(fit is not None and np.isfinite(trend), "drift evidence")
    active = arm != "original"
    if gate is None:
        insist(trend is None and (stats is None or label == "drop"), "unexpected test")
        insist(fit is None and r["trip"] < 0, "missing evidence")
    else:
        insist(
            arm != "no_route" and label is None and len(gate) == 2 and np.all(np.isfinite(gate)),
            "switch evidence",
        )
        change, shift = gate
        accepted = change <= 7 and shift <= 0.020
        if change <= 7 and shift > 0.020:
            cut, _jump, sigma, z, q = fit
            insist(
                type(cut) is int
                and 10 <= cut <= 200
                and np.all(np.isfinite(fit))
                and sigma >= 0.001
                and z >= 0
                and q >= 0,
                "fit",
            )
            accepted = arm != "no_step" and z <= 3 and q <= 35
        else:
            insist(fit is None, "unneeded fit")
        insist(
            (stats is not None) == accepted
            and (trend is not None)
            == (accepted and fit is not None and 210 - fit[0] >= MIN_FRAMES),
            "timing point",
        )
        if accepted and active:
            if arm != "no_alignment" and stats[2] > LOG_THREE:
                accepted = False
            if arm != "no_trend" and trend is not None and trend > LOG_THREE:
                accepted = False
        insist((r["trip"] == 210) == accepted, "gait choice")
    allowed = {"ambiguous", "drop", "fold", "light", "other_light", "timing", "uncertain_timing"}
    insist(label is None or label in allowed, "context")
    support = row["support"]
    if support is not None:
        p, spin, high, z = support
        insist(
            np.all(np.isfinite(support)) and 0 <= p <= 1 and 0 <= high <= 1 and spin >= 0,
            "support evidence",
        )
        veto = (
            (label in ("drop", "fold") and p < 0.8)
            or (label == "fold" and spin < 3)
            or (label == "light" and z > 1.1 and high < 0.5)
        )
        if label == "drop":
            insist((stats is not None) == (not veto), "drop timing")
            if active and arm != "no_alignment" and not veto and stats[1] < 0.9:
                veto = True
        insist(bool(r["events"]) != veto, "support decision")
    if r["events"]:
        insist(
            label is not None and support is not None and arm != "no_guard",
            "intervention",
        )
        insist((r["events"][0][1] >= 14) == (label in ("fold", "uncertain_timing")), "event type")
    if label and not r["events"]:
        insist(r["declined"], "unmarked veto")
    if arm in ("no_speed",):
        insist(r["choice"] == "stay", "speed ablation")
    if arm == "short":
        insist(not r["posterior"], "load ablation")
    expected_projection = (
        r["choice"] == "hold" and r["contact"][3] > 0.35 and arm not in ("no_grip",)
    )
    insist(row["projected"] is bool(expected_projection), "projection")
    opening = row["opening"]
    if row["steps"] <= 12:
        insist(opening is None, "future impulses")
    else:
        insist(len(opening) == 2 and all(type(k) is int and k >= 0 for k in opening), "timing")
    n = row["corrected"]
    insist(type(n) is int and 0 <= n <= (row["steps"] - 210 if row["trip"] >= 0 else 0), "tilt use")
    if r["events"] and label == "drop":
        late, early = opening
        insist(late > 0 and (0.5 + late) / (1 + late + early) > 0.1, "unjustified launch")
    if "observations" in r:
        insist(row["applied"].keys() == r["observations"].keys(), "tilt decisions")
        for t, (shift, pitch) in row["applied"].items():
            insist(np.isfinite(shift) and abs(pitch) <= 0.15, "sensor")
            expected = (
                r["observations"][t][6]
                if r["trip"] >= 0 and int(t) >= 210 and abs(shift) >= 0.015
                else 0.0
            )
            insist(pitch == expected, "inconsistent tilt")
    else:
        insist("applied" not in row, "leaked trace")
    if arm == "walker":
        return
    base = rows["walker"].copy()
    base.pop("observations")
    base.pop("applied")
    if arm in ("no_height", "no_grip", "no_speed", "short") and base["trip"] < 0:
        insist(base == row, "no phase")
    if arm in ("no_step",) and base["fit"] is None:
        insist(base == row, "no step decision")
    if arm in ("no_alignment", "no_trend", "original") and base["timing"] is None:
        insist(base == row, "unchanged response")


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
    insist(len(initial) == len({c.seed for c in log}) == 2 * SIZE, "reused seed")
    touched = set()
    for name in TARGETS:
        for i, (root, path, pick) in enumerate(zip(initial, paths[name], best[name], strict=True)):
            start = 15_500_000_000 + (i // SIZE) * 500_000_000
            insist(start <= root.seed < start + 500_000_000, "seed range")
            insist(
                (root.family, root.lane)
                == (FAMILIES[(i % SIZE) // LANES], i % LANES + (i // SIZE) * LANES),
                "lane order",
            )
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
    insist(len(records) == 121, "expected 121 historical cases")

    def read(name):
        return list(map(json.loads, (root / name).read_text().splitlines()))

    previous = read("stride/results/known.jsonl")
    lines = [v["line"] for v in read("stride/results/failures.jsonl")]
    more = json.loads((root / "loadguard/results/diagnostic.json").read_text())["reranked_lines"]
    for study, indices in (("stride", lines), ("loadguard", more)):
        rows = read(f"{study}/results/search.jsonl")
        previous.extend(rows[j - 1]["case"] for j in indices)
    previous.extend(read("balance/results/failures.jsonl"))
    previous.extend(read("outlook/results/failures.jsonl"))
    previous.extend(read("crosscheck/results/failures.jsonl"))
    previous.extend(read("plateau/results/failures.jsonl"))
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
            ("balance", records[92:104]),
            ("outlook", records[104:111]),
            ("crosscheck", records[111:116]),
            ("plateau", records[116:]),
        )
    }


def effects(log, extra):
    tests = [("walker", m) for m in ABLATIONS] + [("walker", "median5")]
    pairs = [log[c] | row for c, row in extra.items()]
    diffs = np.array([[r[a]["score"] - r[b]["score"] for a, b in tests] for r in pairs])
    groups = diffs.reshape(2 * len(FAMILIES), LANES, -1)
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
            "by_family": dict(
                zip(
                    FAMILIES,
                    groups[:, :, j].reshape(2, len(FAMILIES), LANES).mean((0, 2)),
                    strict=True,
                )
            ),
        }
        for j, ((a, b), d) in enumerate(zip(tests, diffs.T, strict=True))
    }


def paired(log, best):
    # The vector for one seed contains all 6 x 3 differences. Preserve it.
    deltas = np.array(
        [
            [[log[c]["walker"]["score"] - log[c][m]["score"] for m in CONTROLS] for c in best[t]]
            for t in TARGETS
        ]
    )
    groups = deltas.transpose(1, 0, 2).reshape(2 * len(FAMILIES), LANES, -1)
    rng = np.random.default_rng(854221)
    draws = np.zeros((50000, groups.shape[2]))
    for group in groups:
        ix = rng.integers(LANES, size=(len(draws), LANES))
        for i in range(0, len(draws), 1000):
            draws[i : i + 1000] += group[ix[i : i + 1000]].mean(axis=1) / len(groups)
    alpha = 0.05 / (2 * draws.shape[1])
    low, high = np.quantile(draws, [alpha, 1 - alpha], axis=0)
    mean = groups.mean(axis=(0, 1))
    results = {n: {} for n in TARGETS}
    for i, (t, m) in enumerate((t, m) for t in TARGETS for m in CONTROLS):
        results[t][m] = {"mean": mean[i], "low": low[i], "high": high[i], "pass": bool(low[i] > 0)}
    return results


def result(log, paths, best, extra):
    chosen = {c for group in best.values() for c in group}
    tests = paired(log, best)
    passed = sum(v["pass"] and v["mean"] > 0 for group in tests.values() for v in group.values())
    first = [c for c in log if c.trial < 4]
    ahead = sum(int(d["mean"] > 0) for g in tests.values() for d in g.values())
    return {
        "means_ahead": ahead,
        "mean_success": ahead == len(TARGETS) * len(CONTROLS),
        "passed": int(passed),
        "interval_success": bool(passed == len(TARGETS) * len(CONTROLS)),
        "regression": regression(),
        "pairs": tests,
        "panels": [
            {
                name: describe([log[c] for c in cases[p * SIZE : (p + 1) * SIZE]])
                for name, cases in best.items()
            }
            for p in range(2)
        ],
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
