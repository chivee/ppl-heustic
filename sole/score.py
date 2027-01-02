"""Paired factorial analysis. No simulator dependencies."""

import itertools
import json
from collections import Counter

import numpy as np

from causes.contest import CONTROLS
from direct.score import insist
from inertia.score import outcome
from sole.study import ARMS, RESULTS, SIZE, cases, keyfile


def audit(r):
    rows = r["rows"]
    insist(set(rows) == set(ARMS + CONTROLS), "incomplete methods")
    for result in rows.values():
        outcome(result)
    choice = r["choice"]
    insist(choice in ARMS[:-1] and rows["adaptive"] == rows[choice], "different selected score")
    p = r["probe"]
    if choice == "stay":
        insist(all(rows[k] == rows["stay"] for k in ARMS), "inconsistent rejection")
    if p is None:
        insist(rows["stay"]["steps"] <= 405 and choice == "stay", "missing measurement")
        return
    insist(min(rows[k]["steps"] for k in ARMS) > 405, "early measurement")
    w = np.array(p["belief"])
    insist(w.shape == (3,) and min(w) > 0 and abs(w.sum() - 1) < 1e-12, "belief")
    insist(0.68 <= p["grip"] <= 1.32 and 0 <= p["noise"] <= 0.3, "estimate")
    if choice != "stay":
        insist(p["noise"] < 0.012, "sensor threshold")
        insist(choice == ("shorter" if w[2] > 0.60 else "faster"), "wrong adjustment")


def verify():
    key = keyfile(RESULTS / "seed.txt")
    out = []
    with (RESULTS / "trials.jsonl").open() as f:
        for spec, line in zip(cases(key), f, strict=True):
            r = json.loads(line)
            insist(spec == r["case"], "changed case")
            audit(r)
            out.append(r)
    insist(len({r["case"]["seed"] for r in out}) == SIZE, "duplicate roots")
    insist(
        (RESULTS / "nominal.csv").read_bytes()
        == (RESULTS.parents[1] / "stride/results/nominal.csv").read_bytes(),
        "nominal",
    )
    past = list(map(json.loads, (RESULTS / "known.jsonl").read_text().splitlines()))
    baseline = list(
        map(
            json.loads, (RESULTS.parents[1] / "stride/results/known.jsonl").read_text().splitlines()
        )
    )
    for a, b in zip(past, baseline, strict=True):
        insist(
            a["seed"] == b["seed"]
            and a["family"] == b["family"]
            and a["steps"] >= 900
            and a["score"] >= 4000,
            "old case",
        )
    insist(len(past) == 19, "missing regression")
    return out


def diff(r, k):
    return r["rows"]["adaptive"]["score"] - r["rows"][k]["score"]


def contrasts(r):
    p = r["probe"]
    actual = r["case"]["friction"]
    gain = abs(actual - 1) - abs(actual - p["grip"]) if p else 0.0
    return [gain] + [diff(r, k) for k in ARMS[:-1]]


def tests(records):
    d = np.array(list(map(contrasts, records))).reshape(2, SIZE // 2, 8, 4).mean(2)
    rng = np.random.default_rng(449888)
    draws = np.zeros((50000, 4))
    for part in d:
        draws += part[rng.integers(len(part), size=(len(draws), len(part)))].mean(1) / 2
    lo, hi = np.quantile(draws, [0.05 / 8, 1 - 0.05 / 8], axis=0)
    return {
        k: {"mean": m, "low": l, "high": h, "pass": bool(m > 0 and l > 0)}
        for k, m, l, h in zip(("friction", *ARMS[:-1]), d.mean((0, 1)), lo, hi, strict=True)
    }


def describe(rows):
    data = [(r["case"], r["probe"]) for r in rows if r["probe"]]
    metrics = {}
    if data:
        metrics = {
            "grip": np.mean([abs(p["grip"] - c["friction"]) for c, p in data]),
            "unit": np.mean([abs(1 - c["friction"]) for c, p in data]),
            "median5": np.mean([abs(p["short"] - c["mass"]) for c, p in data]),
            "mass": np.mean([abs(p["posterior"] - c["mass"]) for c, p in data]),
            "fixed_pitch": np.mean([abs(p["initial"] - c["bias"]) for c, p in data]),
            "pitch": np.mean([abs(p["pitch"] - c["bias"]) for c, p in data]),
            "high": sum(c["friction"] > 1 for c, p in data),
            "detected": sum(c["friction"] > 1 and p["belief"][2] > 0.60 for c, p in data),
            "false_high": sum(c["friction"] <= 1 and p["belief"][2] > 0.60 for c, p in data),
            "brier": np.mean([(p["belief"][2] - float(c["friction"] > 1)) ** 2 for c, p in data]),
        }
    return {
        "n": len(rows),
        "measured": len(data),
        "errors": metrics,
        "actions": dict(Counter(r["choice"] for r in rows)),
        "outcomes": {
            k: {
                "mean": np.mean([r["rows"][k]["score"] for r in rows]),
                "steps": np.mean([r["rows"][k]["steps"] for r in rows]),
                "full": sum(r["rows"][k]["steps"] == 1000 for r in rows),
                "wins": sum(diff(r, k) > 0 for r in rows),
                "losses": sum(diff(r, k) < 0 for r in rows),
            }
            for k in ARMS + CONTROLS
        },
    }


def value(data):
    """Decompose the difference from always accelerating with a true-label rule."""

    def payoff(r, m):
        return r["rows"][m]["score"]

    def correct(r):
        return payoff(r, "shorter" if r["case"]["friction"] > 1 else "faster")

    # When the guard rejects a switch, both branches keep Stride.
    truth = np.array([correct(r) for r in data])
    chosen = np.array([payoff(r, "adaptive") for r in data])
    faster = np.array([payoff(r, "faster") for r in data])
    best = np.array([max(payoff(r, m) for m in ("shorter", "faster")) for r in data])
    return {
        "true_label_score": truth.mean(),
        "true_label_minus_faster": (truth - faster).mean(),
        "estimated_minus_true_label": (chosen - truth).mean(),
        "estimated_minus_faster": (chosen - faster).mean(),
        "best_of_two_minus_true_label": (best - truth).mean(),
        "best_of_two_minus_estimated": (best - chosen).mean(),
    }


def result(data):
    groups = {}
    for m in CONTROLS:
        worst = [min(batch, key=lambda r: diff(r, m)) for batch in itertools.batched(data, 8)]
        groups[m] = describe(worst) | {"codes": [r["case"]["code"] for r in worst]}
    primary = tests(data)
    return {
        "primary": primary,
        "value": value(data),
        "success": all(x["pass"] for x in primary.values()),
        "all": describe(data),
        "cells": {str(i): describe(data[i::8]) for i in range(8)},
        "choices": {
            m: describe([r for r in data if r["choice"] == m])
            for m in ARMS[:-1]
            if any(r["choice"] == m for r in data)
        },
        "worst": groups,
    }


if __name__ == "__main__":
    print(json.dumps(result(verify()), indent=2, allow_nan=False))
