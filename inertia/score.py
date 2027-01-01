"""Reconstruct all five attack trees, check pairings and score the original data."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from direct.score import insist
from inertia.contest import (
    CONTROLS,
    FAMILIES,
    LANES,
    METHODS,
    SIZE,
    TARGETS,
    contest,
    switches,
    tape,
)
from inertia.run import RESULTS, ROOT, locked, read_key

CHECKPOINTS = (10, 50, 100, 200, 400)


def outcome(row, measured=False, onset=0):
    fields = {"steps", "score"}
    if measured:
        fields.add("estimates")
    insist(set(row) == fields, "bad outcome fields")
    insist(type(row["steps"]) is int and 1 <= row["steps"] <= 1000, "bad duration")
    insist(type(row["score"]) in (int, float) and np.isfinite(row["score"]), "bad reward")
    if measured:
        trace = row["estimates"]
        labels = [str(t) for t in (-1, *CHECKPOINTS) if 0 <= onset + t < row["steps"]]
        insist(set(trace) == {"last", *labels}, "missing estimates")
        previous_count = 0
        for label in [*labels, "last"]:
            mean, sd, n = trace[label]
            insist(
                0.75999 < mean < 1.24001
                and 0 <= sd <= 0.24001
                and type(n) is int
                and previous_count <= n,
                "bad mass posterior",
            )
            previous_count = n


def check_record(case, block):
    insist(block["case"] == (asdict(case) | dict(point=list(case.point))), "case mismatch")


def broken(row):
    return row["adaptive"]["steps"] < 500 and any(
        row[m]["steps"] >= 900 and row[m]["score"] >= 4000 for m in CONTROLS
    )


def objective(row, name):
    # Independently of contest.rank: highest priority wins, earlier ties prevail.
    a, b, new = (row[m]["score"] for m in METHODS)
    return {
        "break": (broken(row), max(a, b) - new),
        "stronger": max(a, b) - new,
        "raw": a - new,
        "threshold": b - new,
        "lowest": -new,
    }[name]


def verify(folder=RESULTS):
    locked()
    key = read_key(folder / "seed.txt")
    with (folder / "search.jsonl").open() as stream:

        def read(cases):
            for case in cases:
                item = json.loads(next(stream))
                check_record(case, item)
                r = item["rows"]
                measured = case.family == "traction" and case.trial < 4
                expected = set(METHODS) | ({"fixed"} if measured else set())
                insist(set(r) == expected, "missing policy")
                for m, v in r.items():
                    outcome(v, measured and m == "adaptive")
                yield r

        log, paths, best = contest(key, read)
        insist(next(stream, None) is None, "extra search records")

    starts = [c for c in log if c.trial == 0]
    insist(len(starts) == len({c.seed for c in log}) == SIZE, "reused seed")
    coverage = set()
    for name in TARGETS:
        for start, path, pick in zip(starts, paths[name], best[name], strict=True):
            insist([c.trial for c in path] == list(range(8)), "budget changed")
            insist(
                all(
                    (c.seed, c.lane, c.family) == (start.seed, start.lane, start.family)
                    for c in path
                ),
                "changed seed or family",
            )
            insist(
                path[:4] == paths["break"][FAMILIES.index(start.family) * LANES + start.lane][:4],
                "different starting points",
            )
            insist(max(path, key=lambda c: objective(log[c], name)) == pick, "wrong winner")
            coverage.update(path)
    insist(coverage == set(log), "orphan search records")

    refs, changes = {}, []
    with (folder / "reference.jsonl").open() as stream:
        for c, line in zip((c for c in log if c.trial < 4), stream, strict=True):
            item = json.loads(line)
            check_record(c, item)
            outcome(item["previous"])
            refs[c] = item["previous"]
    with (folder / "changes.jsonl").open() as stream:
        for spec, line in zip(switches(key), stream, strict=True):
            item = json.loads(line)
            insist(item["setting"] == spec, "unexpected switch")
            insist(set(item["rows"]) == {*METHODS, "fixed"}, "missing switch control")
            for m, v in item["rows"].items():
                outcome(v, m == "adaptive", spec["onset"])
            changes.append(item)
    return log, paths, best, refs, changes


def paired(log, best):
    # Flatten only inside a matched seed. Preserve all targets and controls.
    contrasts = np.array(
        [
            [
                [log[c]["adaptive"]["score"] - log[c][m]["score"] for m in CONTROLS]
                for c in best[target]
            ]
            for target in TARGETS
        ]
    )
    diff = contrasts.transpose(1, 0, 2).reshape(len(FAMILIES), LANES, -1)
    rng = np.random.default_rng(610229)
    boot = np.zeros((50000, diff.shape[-1]))
    for group in diff:
        indices = rng.integers(LANES, size=(len(boot), LANES))
        for i in range(0, len(boot), 1000):
            boot[i : i + 1000] += group[indices[i : i + 1000]].mean(axis=1) / len(FAMILIES)
    lo, hi = np.quantile(boot, [0.0025, 0.9975], axis=0)
    se = np.sqrt(diff.var(axis=1, ddof=1).sum(0) / LANES) / len(FAMILIES)
    means = diff.mean(axis=(0, 1))
    output = {name: {} for name in TARGETS}
    for j, (name, method) in enumerate((n, m) for n in TARGETS for m in CONTROLS):
        output[name][method] = dict(mean=means[j], low=lo[j], high=hi[j], se=se[j])
    return output


def describe(rows):
    a = np.array([r["adaptive"]["score"] for r in rows])
    methods = {}
    for m in rows[0]:
        if not all(m in r for r in rows):
            continue
        b = np.array([r[m]["score"] for r in rows])
        methods[m] = dict(
            mean=b.mean(),
            full=sum(r[m]["steps"] == 1000 for r in rows),
            wins=int((a > b).sum()),
            losses=int((a < b).sum()),
        )
    higher = [max(r[m]["score"] for m in CONTROLS) for r in rows]
    return dict(
        n=len(rows),
        methods=methods,
        beats_both=int((a > higher).sum()),
        vs_best=(a - higher).mean(),
        broken=sum(broken(r) for r in rows),
    )


def diagnose(pairs, switch):
    rows = [r for _, r in pairs]
    report = describe(rows)
    errors = {}
    for k in (["-1"] if switch else []) + list(map(str, CHECKPOINTS)) + ["last"]:
        sample = [
            (truth, r["adaptive"]["estimates"][k])
            for truth, r in pairs
            if k in r["adaptive"]["estimates"]
        ]
        if not sample:
            continue
        target = np.array([z[0] for z in sample])
        if k == "-1":
            target.fill(1.0)
        mu, sd, _ = np.array([z[1] for z in sample]).T
        error = abs(mu - target)
        errors[k] = dict(
            n=len(sample),
            mae=error.mean(),
            nominal_mae=abs(target - 1.0).mean(),
            mean_sd=sd.mean(),
            within_two_sd=float((error <= 2 * sd).mean()),
        )
    return report | dict(estimation=errors)


def regression():
    with (ROOT.parent / "blind/results/nominal.csv").open() as f:
        reference = [r for r in csv.DictReader(f) if r["method"] == "raw"]
    with (RESULTS / "nominal.csv").open() as f:
        nominal = list(csv.DictReader(f))
    exact = 0
    for i, old, new in zip(range(60040000, 60040256), reference, nominal, strict=True):
        insist(int(old["seed"]) == int(new["seed"]) == i, "wrong normal seeds")
        exact += all(old[k] == new[k] for k in ("return", "steps", "outcome"))
    six = [json.loads(line)["rows"] for line in (RESULTS / "six.jsonl").read_text().splitlines()]
    insist(len(six) == 6 and all(r["previous"]["steps"] < 500 for r in six), "bad old cases")
    solved = sum(r["adaptive"]["steps"] >= 900 and r["adaptive"]["score"] >= 4000 for r in six)
    return dict(
        normal_matches=exact,
        normal_mean=np.mean([float(r["return"]) for r in nominal]),
        old_solved=solved,
        six=describe(six),
    )


def selections(log, paths, best):
    lines = {c: i for i, c in enumerate(log, start=1)}
    for name in TARGETS:
        for path, c in zip(paths[name], best[name], strict=True):
            yield dict(
                target=name,
                family=c.family,
                lane=c.lane,
                seed=c.seed,
                search_lines=[lines[x] for x in path],
                chosen=lines[c],
                broken=broken(log[c]),
                rows={m: log[c][m] for m in METHODS},
            )


def diagnostic_effect(rows, reference, strata, cluster_size):
    """Descriptive paired uncertainty. Group proposals sharing one seed."""
    delta = np.array([r["adaptive"]["score"] - r[reference]["score"] for r in rows])
    groups = delta.reshape(strata, -1, cluster_size).mean(axis=2)
    rng = np.random.default_rng(632017)
    draws = np.zeros(20000)
    for group in groups:
        indices = rng.integers(len(group), size=(len(draws), len(group)))
        draws += group[indices].mean(axis=1) / strata
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(mean=delta.mean(), low=lo, high=hi)


def result(log, paths, best, refs, changes):
    reg = regression()
    intervals = paired(log, best)
    passed = (
        reg["normal_matches"] == 256
        and reg["old_solved"] == 6
        and all(v["low"] > 0 for group in intervals.values() for v in group.values())
    )
    targets = {}
    for name, picks in best.items():
        selected = describe([log[c] for c in picks])
        selected["families"] = {
            f: describe([log[c] for c in picks if c.family == f]) for f in FAMILIES
        }
        selected["lowest_line"] = min(
            (s for s in selections(log, paths, best) if s["target"] == name),
            key=lambda s: s["rows"]["adaptive"]["score"],
        )["chosen"]
        targets[name] = selected
    initial = [log[c] | {"previous": old} for c, old in refs.items()]
    static = [(tape(c)[2]["mass_scale"], log[c]) for c in refs if c.family == "traction"]
    switched = [(item["setting"]["mass"], item["rows"]) for item in changes]
    groups = {"all": switched}
    for label, std in (("clean", 0.0), ("noise", 0.003)):
        for category, light in (("lighter", True), ("heavier", False)):
            groups[label + "_" + category] = [
                p
                for p, item in zip(switched, changes, strict=True)
                if item["setting"]["sigma"] == std and (p[0] < 1.0) == light
            ]
    switch_rows = [row for name, pairs in groups.items() if name != "all" for _, row in pairs]
    diagnostic = dict(
        initial_vs_previous=diagnostic_effect(initial, "previous", len(FAMILIES), 4),
        static_vs_fixed=diagnostic_effect([row for _, row in static], "fixed", 1, 4),
        switch_vs_fixed=diagnostic_effect(switch_rows, "fixed", 4, 1),
    )
    picks = {c for cases in best.values() for c in cases}
    return dict(
        passed=passed,
        regression=reg,
        paired=intervals,
        targets=targets,
        search_points=len(log),
        selections=SIZE * len(TARGETS),
        distinct_selected=len(picks),
        distinct_breaks=sum(broken(log[c]) for c in picks),
        broken_seeds=len({c.seed for c in picks if broken(log[c])}),
        rollouts=sum(map(len, log.values())) + len(refs) + 4 * len(changes),
        diagnostic=diagnostic,
        shared_initial=describe(initial),
        static=diagnose(static, False),
        changes={name: diagnose(pairs, True) for name, pairs in groups.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=RESULTS)
    parser.add_argument("--selections", action="store_true")
    args = parser.parse_args()
    data = verify(args.folder)
    if args.selections:
        for item in selections(*data[:3]):
            print(json.dumps(item, separators=(",", ":"), allow_nan=False))
    else:
        print(json.dumps(result(*data), indent=2, allow_nan=False))
