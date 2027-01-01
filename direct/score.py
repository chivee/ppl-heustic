"""Rebuild the entire adaptive search. Read all primary outcomes from its log."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from direct.attack import BUDGET, CONTROLS, FAMILIES, LANES, METHODS, merit, tournament
from direct.run import ROOT, locked, reference, seed, trial

RESULTS = ROOT / "results"


def insist(condition, message):
    if not condition:
        raise ValueError(message)


def nominal():
    with (ROOT.parent / "blind/results/nominal.csv").open() as f:
        ref = [r for r in csv.DictReader(f) if r["method"] == "raw"]
    with (RESULTS / "nominal.csv").open() as f:
        current = list(csv.DictReader(f))
    same = 0
    for i, old, new in zip(range(60040000, 60040256), ref, current, strict=True):
        insist(i == int(old["seed"]) == int(new["seed"]), "unexpected nominal seed")
        same += all(old[k] == new[k] for k in ("return", "steps", "outcome"))
    return dict(exact=same, mean=float(np.mean([float(r["return"]) for r in current])))


def checked(row):
    insist(set(row) == {"score", "steps"} and np.isfinite(row["score"]) and
           type(row["steps"]) is int and 1 <= row["steps"] <= 1000, "bad episode")
    return row


def check_case(c, block):
    insist(block["case"] == (asdict(c) | dict(point=list(c.point))), "case mismatch")


def verify(folder=RESULTS):
    locked()
    key = seed(folder / "seed.txt")
    log = {}
    with (folder / "search.jsonl").open() as stream:
        def read(jobs):
            rows = []
            for c in jobs:
                block = json.loads(next(stream))
                check_case(c, block)
                insist(c not in log and set(block["rows"]) == set(METHODS), "bad record")
                log[c] = {m: checked(block["rows"][m]) for m in METHODS}
                rows.append(log[c])
            return rows
        picks = tournament(key, read)
        insist(next(stream, None) is None, "extra records")
    n = len(FAMILIES)*LANES
    insist(len(picks) == n and len(log) == n*sum(BUDGET), "unexpected search budget")
    insist({c.seed for c in picks} == {c.seed for c in log} and
           len({c.seed for c in picks}) == n, "seed substitution or reuse")

    # Independent selection check using the logged scores alone.
    groups = {c.seed: [] for c in picks}
    for c in log:
        groups[c.seed].append(c)
    for c in picks:
        group = groups[c.seed]
        insist([x.trial for x in group] == list(range(sum(BUDGET))), "trial order")
        insist(c == max(group, key=lambda x: merit(log[x])), "winner mismatch")

    old = {}
    with (folder / "previous.jsonl").open() as f:
        for c, line in zip(picks, f, strict=True):
            block = json.loads(line)
            check_case(c, block)
            old[c] = checked(block["v041"])
    return log, picks, old, groups


def paired(picks, log):
    expected = [(f, i) for f in FAMILIES for i in range(LANES)]
    insist([(c.family, c.lane) for c in picks] == expected, "wrong pairing order")
    diff = np.array([[log[c]["direct"]["score"]-log[c][m]["score"] for m in CONTROLS]
                     for c in picks]).reshape(len(FAMILIES), LANES, -1)
    rng = np.random.default_rng(5102027)
    boot = np.zeros((40000, len(CONTROLS)))
    for g in diff:
        boot += g[rng.integers(LANES, size=(len(boot), LANES))].mean(axis=1)/len(FAMILIES)
    low, high = np.quantile(boot, [.0125, .9875], axis=0)
    se = np.sqrt(diff.var(axis=1, ddof=1).sum(axis=0)/LANES)/len(FAMILIES)
    return {m: dict(mean=float(diff[:, :, i].mean()), low=float(low[i]),
                    high=float(high[i]), se=float(se[i])) for i, m in enumerate(CONTROLS)}


def describe(cases, log, old=None):
    d = np.array([log[c]["direct"]["score"] for c in cases])
    methods = {}
    for m in METHODS + (("v041",) if old is not None else ()):
        rows = [old[c] if m == "v041" else log[c][m] for c in cases]
        a = np.array([r["score"] for r in rows])
        methods[m] = dict(mean=float(a.mean()), completed=sum(r["steps"] == 1000 for r in rows),
                          wins_for_direct=int((d > a).sum()), ties=int((d == a).sum()),
                          losses_for_direct=int((d < a).sum()))
    ranks = [merit(log[c]) for c in cases]
    return dict(n=len(cases), methods=methods, breaks=sum(v[0] for v in ranks),
                beats_both=sum(v[1] < 0 for v in ranks),
                mean_vs_best=-float(np.mean([v[1] for v in ranks])))


def alternatives(groups, log):
    def value(c, rule):
        row = log[c]
        direct = row["direct"]["score"]
        if rule == "lowest_return":
            return -direct
        if rule == "largest_regret":
            return merit(row)[1]
        return row[rule]["score"] - direct
    out = {}
    for rule in ("lowest_return", "largest_regret", *CONTROLS):
        cases = [max(group, key=lambda c: value(c, rule)) for group in groups.values()]
        out[rule] = describe(cases, log)
    return out


def result(folder=RESULTS, replay=False):
    log, picks, old, groups = verify(folder)
    if replay:
        # Verification is exact and cannot update the scores used by this report.
        with ProcessPoolExecutor(4) as pool:
            for c, r in zip(picks, pool.map(trial, picks), strict=True):
                insist(r == log[c], f"search replay mismatch {c}")
            for c, r in zip(picks, pool.map(reference, picks), strict=True):
                insist(r == old[c], f"reference replay mismatch {c}")
    clean = nominal()
    contrasts = paired(picks, log)
    cases = [dict(case=asdict(c), rows=log[c], v041=old[c], broken=merit(log[c])[0])
             for c in picks]
    summary = dict(nominal=clean, search_points=len(log), episodes=len(log)*3+len(old),
                   passed=clean["exact"] == 256 and all(z["low"] > 0 for z in contrasts.values()),
                   paired=contrasts, selected=describe(picks, log, old),
                   by_family={f: describe([c for c in picks if c.family == f], log, old)
                              for f in FAMILIES},
                   original_six=describe(picks[:6*LANES], log, old),
                   delay_three=describe(picks[6*LANES:], log, old),
                   alternative_rules=alternatives(groups, log),
                   lowest=min(cases, key=lambda x: x["rows"]["direct"]["score"]),
                   largest_deficit=max(cases, key=lambda x: merit(x["rows"])[1]),
                   failure_seeds=[row["case"]["seed"] for row in cases if row["broken"]])
    return summary, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=RESULTS)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--selected", action="store_true")
    args = parser.parse_args()
    summary, cases = result(args.folder, args.replay)
    if args.selected:
        for case in cases:
            print(json.dumps(case, separators=(",", ":"), allow_nan=False))
    else:
        print(json.dumps(summary, indent=2, allow_nan=False))
