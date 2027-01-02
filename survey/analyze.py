"""Audit the committed raw data and build the comparison tables using the standard library."""

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist, fmean, stdev

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CONTROLS = ("W500", "Global", "S160", "A2")
METHODS = (*CONTROLS, "Belief", "NoChange", "NoRetest")
Z = NormalDist().inv_cdf(1 - 0.05 / (2 * 24))


def save(name, rows):
    with (OUT / name).open("w") as fp:
        w = csv.writer(fp, lineterminator="\n")
        for row in rows:
            w.writerow([round(v, 8) if isinstance(v, float) else v for v in row])


def stats(d):
    return sum(x > 0 for x in d), sum(x == 0 for x in d), sum(x < 0 for x in d)


def bandit_rows(path, start, count):
    scores = {}
    with gzip.open(path, "rt") as fp:
        for r in csv.DictReader(fp):
            key = (int(r["problem"]), int(r["seed"]), r["method"])
            value = float(r["regret"]), int(r["reward"])
            assert key not in scores and all(0 <= v <= 20000 for v in value)
            assert 0 <= int(r["resets"]) <= 20000
            scores[key] = value
    assert len(scores) == count * len(METHODS) * 6
    seeds = range(start, start + count)
    for p in [*range(6), "all"]:
        problems = range(6) if p == "all" else [p]

        def series(method, k, problems=problems):
            return [fmean(scores[i, s, method][k] for i in problems) for s in seeds]

        base = series("Belief", 0)
        for opponent in METHODS:
            other = series(opponent, 0)
            d = [a - b for a, b in zip(other, base, strict=True)]
            gain = fmean(d)
            primary = p != "all" and opponent in CONTROLS
            margin = Z * stdev(d) / math.sqrt(count)
            yield [
                p,
                opponent,
                count,
                fmean(other),
                fmean(series(opponent, 1)),
                gain,
                gain - margin if primary else "",
                gain + margin if primary else "",
                *(stats(d) if opponent != "Belief" else ("", "", "")),
            ]


def bandits():
    yield [
        "panel",
        "problem",
        "method",
        "pairs",
        "regret",
        "reward",
        "advantage",
        "lo",
        "hi",
        "wins",
        "ties",
        "losses",
    ]
    for panel, (start, count, _) in json.loads((HERE / "seeds.json").read_text()).items():
        rows = list(bandit_rows(OUT / f"{panel}.csv.gz", start, count))
        primary = [r for r in rows if r[6] != ""]
        overall = [r for r in rows if r[0] == "all"]
        assert len(primary) == 24
        print(
            panel,
            "positive",
            sum(r[5] > 0 for r in primary),
            "lower > 0",
            sum(r[6] > 0 for r in primary),
            "regret",
            {r[1]: round(r[3], 3) for r in overall},
        )
        for r in rows:
            yield [panel, *r]


def walker():
    yield [
        "condition",
        "value",
        "pairs",
        "hl",
        "drive",
        "advantage",
        "wins",
        "ties",
        "losses",
        "choices",
    ]
    groups = defaultdict(dict)
    with (OUT / "walker.csv").open() as fp:
        for r in csv.DictReader(fp):
            g = groups[r["condition"], r["value"]]
            seed = int(r["seed"])
            assert seed not in g
            g[seed] = r
    assert len(groups) == 24
    for key, g in groups.items():
        assert set(g) == set(range(10))

        def series(k, g=g):
            return [float(r[k]) for r in g.values()]

        a, b = series("drive"), series("hl")
        d = [x - y for x, y in zip(a, b, strict=True)]
        assert all(math.isfinite(x) for x in d)
        yield [
            *key,
            len(g),
            fmean(b),
            fmean(a),
            fmean(d),
            *stats(d),
            sum(r["choice"] != "-" for r in g.values()),
        ]


def heur():
    yield [
        "task",
        "stage",
        "cases",
        "policy",
        "score",
        "published_mean",
        "published_best",
        "vs_mean",
        "vs_best",
        "vs_greedy",
        "wins_vs_greedy",
        "ties_vs_greedy",
        "losses_vs_greedy",
    ]
    groups = defaultdict(dict)
    with (OUT / "heur.csv").open() as fp:
        for r in csv.DictReader(fp):
            g = groups[r["task"], int(r["stage"])]
            key = r["policy"], r["case"]
            assert key not in g
            g[key] = float(r["score"])
    assert len(groups) == 9
    for (task, stage), g in groups.items():
        assert stage in range(3) and task in ["dispatch", "cartpole", "grid"]
        n = 24 if task == "dispatch" else 64
        name = "forecast" if task == "dispatch" else "reference"
        public = [
            value
            for (policy, case), value in g.items()
            if policy.startswith(task + "__") and case == "mean"
        ]
        assert len(public) == 15 and len(g) == 15 + (n + 1) * (2 if task == "dispatch" else 1)

        def scores(k, g=g, n=n):
            values = [g[k, str(i)] for i in range(n)]
            assert g[k, "mean"] == round(sum(values) / n, 6)
            return values

        values = scores(name)
        score = g[name, "mean"]
        extra = [""] * 4
        if task == "dispatch":
            delta = [x - y for x, y in zip(values, scores("greedy"), strict=True)]
            extra = [fmean(delta), *stats(delta)]
        yield [
            task,
            stage,
            n,
            name,
            score,
            fmean(public),
            max(public),
            score - fmean(public),
            score - max(public),
            *extra,
        ]


def dispatch():
    """Exploratory paired dispersion by fixed policy. Treat stages as strata."""
    source = defaultdict(dict)
    means = defaultdict(dict)
    with (OUT / "heur.csv").open() as fp:
        for r in csv.DictReader(fp):
            if r["task"] == "dispatch":
                if r["case"] == "mean":
                    means[r["policy"]][int(r["stage"])] = float(r["score"])
                else:
                    source[r["policy"]][int(r["stage"]), int(r["case"])] = float(r["score"])
    with (OUT / "dispatch_replay.csv").open() as fp:
        for r in csv.DictReader(fp):
            group = source[r["policy"]]
            key = int(r["stage"]), int(r["case"])
            assert key not in group
            group[key] = float(r["score"])
    assert set(source) == set(means) and len(source) == 17
    for name, group in source.items():
        assert len(group) == 72
        for stage in range(3):
            assert round(sum(group[stage, i] for i in range(24)) / 24, 6) == means[name][stage]
    yield [
        "opponent",
        "final_test_mean",
        "advantage",
        "paired_se",
        "lo_descriptive",
        "hi_descriptive",
        "wins",
        "ties",
        "losses",
    ]
    ours = source.pop("forecast")
    for name in sorted(source, key=lambda name: -fmean(means[name].values())):
        deltas = [[ours[s, i] - source[name][s, i] for i in range(24)] for s in range(3)]
        pair = [x for row in deltas for x in row]
        se = math.sqrt(sum(stdev(row) ** 2 / 24 for row in deltas)) / 3
        gap = fmean(pair)
        yield [
            name,
            fmean(means[name].values()),
            gap,
            se,
            gap - 1.96 * se,
            gap + 1.96 * se,
            *stats(pair),
        ]


if __name__ == "__main__":
    save("walker_table.csv", walker())
    save("heur_table.csv", heur())
    save("bandit_table.csv", bandits())
    save("dispatch_table.csv", dispatch())
