"""Secondary diagnostics on frozen branches. No search or policy updates."""

import json
from collections import Counter

import numpy as np

from direct.score import insist
from drive.contest import STRATA
from drive.score import arm, read


def outcome(r, name):
    return r["scores"][arm(r, name)]["score"]


def loss(r, name):
    """Regret to the best of the two actual closed-loop returns."""
    return outcome(r, "hindsight") - outcome(r, name)


def decompose(rows, reference):
    cells = {}
    by_line = []
    for i, r in enumerate(rows, 1):
        if r["estimates"] is None:
            continue
        light = r["case"]["mass"] < 0.96
        p = r["estimates"]["recent"][1]
        q = r["estimates"][reference][1]
        improved = (p - light) ** 2 < (q - light) ** 2
        d = outcome(r, "recent") - outcome(r, reference)
        insist(abs(loss(r, reference) - loss(r, "recent") - d) < 1e-8, "regret identity")
        if d:
            by_line.append((float(d), i))
        k = (
            ("better" if improved else "other")
            + "_"
            + ("gain" if d > 0 else "loss" if d < 0 else "tie")
        )
        cell = cells.setdefault(k, {"count": 0, "total": 0.0})
        cell["count"] += 1
        cell["total"] += d
    # Each seed carries two worlds, regardless of eligibility.
    d = np.array([outcome(r, "recent") - outcome(r, reference) for r in rows])
    pair = d.reshape(-1, 2).sum(1)
    l1o = (d.sum() - pair) / (len(d) - 2)
    return {
        "cells": cells,
        "wins": sum(1 for v, i in by_line if v > 0),
        "losses": sum(1 for v, i in by_line if v < 0),
        "same_action": sum(arm(r, "recent") == arm(r, reference) for r in rows),
        "best_lines": sorted((v, i) for v, i in by_line if v > 0)[-5:][::-1],
        "worst_lines": sorted((v, i) for v, i in by_line if v < 0)[:5],
        "leave_one_seed_out": [float(l1o.min()), float(l1o.max())],
        "gain": float(d.mean()),
    }


def diagnostic(rows):
    eligible = [r for r in rows if r["estimates"]]
    oracle = [outcome(r, "oracle") - outcome(r, "hindsight") for r in eligible]
    estimate = {}
    for name in ("impulse", "short", "hybrid", "recent"):
        active = np.array([arm(r, name) == "fast" for r in eligible])
        advantage = np.array([outcome(r, "fast") - outcome(r, "safe") for r in eligible])
        incorrect = active != (advantage > 0)
        regret = np.where(incorrect, abs(advantage), 0)
        state = np.array([r["case"]["mass"] < 0.96 for r in eligible])
        estimate[name] = {
            "wrong_mass_choice": int((active != state).sum()),
            "lower_return_choice": int((regret > 0).sum()),
            "mean_regret": float(regret.mean()),
            "mistakes_over_1000": int((regret > 1000).sum()),
            "p95": float(np.quantile(regret, 0.95)),
        }
    exact = np.array([arm(r, "recent") == arm(r, "oracle") for r in eligible])
    groups = {}
    for g in STRATA:
        groups[g] = {}
        for label, light in [("normal", False), ("light", True)]:
            sample = [
                r for r in rows if r["case"]["group"] == g and (r["case"]["mass"] < 0.96) == light
            ]
            groups[g][label] = float(
                np.mean([outcome(r, "fast") - outcome(r, "safe") for r in sample])
            )
    # Endpoint includes all cases. Probability errors require a decision.
    path = []
    for t in np.linspace(0, 1, 21):
        score = 0.0
        count = 0
        sq = 0.0
        for r in rows:
            e = r["estimates"]
            if not e:
                score += outcome(r, "cadence")
                continue
            p = (1 - t) * e["impulse"][1] + t * e["recent"][1]
            sq += (p - (r["case"]["mass"] < 0.96)) ** 2
            count += int(p > 0.75)
            score += outcome(r, "fast" if p > 0.75 else "safe")
        path.append([float(t), float(sq / len(eligible)), count, float(score / len(rows))])
    return {
        "counts": dict(Counter(r["selected"] or "unchanged" for r in rows)),
        "vs": {name: decompose(rows, name) for name in ("impulse", "short", "hybrid")},
        "exact_mass_arm": int(exact.sum()),
        "oracle_lower_return_choices": sum(x < 0 for x in oracle),
        "oracle_mean_regret": -float(np.mean(oracle)),
        "regret_per_decision": estimate,
        "fast_minus_safe": groups,
        "mix_weight_brier_fast_return": path,
    }


if __name__ == "__main__":
    print(json.dumps(diagnostic(read()), indent=2, allow_nan=False))
