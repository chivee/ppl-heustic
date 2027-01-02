"""Paired policy outcomes, guard timing and contact decisions. Descriptive only."""

import json
from collections import defaultdict

import numpy as np

from balance.score import verify
from causes.contest import FAMILIES, disturbance
from direct.score import insist
from rescue.selection import sensitivity
from stride.diagnostic import summarize


def gains(a, b):
    paired = list(zip(a, b, strict=True))
    if not paired:
        return {"n": 0}
    delta = np.array([x["score"] - y["score"] for x, y in paired])
    return {
        "n": len(delta),
        "mean": float(delta.mean()),
        "net": float(delta.sum()),
        "wins": int(sum(delta > 0)),
        "ties": int(sum(delta == 0)),
        "losses": int(sum(delta < 0)),
        "both_full": sum(x["steps"] == y["steps"] == 1000 for x, y in paired),
        "rescued": sum(x["steps"] == 1000 > y["steps"] for x, y in paired),
        "lost_finish": sum(x["steps"] < 1000 == y["steps"] for x, y in paired),
        "both_short": sum(x["steps"] < 1000 and y["steps"] < 1000 for x, y in paired),
        "worst": float(delta.min()),
    }


def branch(row):
    if row["trip"] >= 0:
        return "phase_after_pulse" if row["events"] else "phase"
    if row["events"]:
        return "early" if row["events"][0][1] >= 14 else "near"
    return "declined" if row["declined"] else "untouched"


def changes(log, cases):
    blocks = defaultdict(list)
    for c in cases:
        row = log[c]["walker"]
        base = log[c]["median5"]
        if row["events"]:
            start = row["events"][0][0]
            insist(start < base["steps"], "recovery starts after the two trajectories split")
        blocks[branch(row)].append((row, base))
    out = {}
    for key, pairs in blocks.items():
        effect = gains(*zip(*pairs))
        if pairs[0][0]["events"]:
            before = [y["steps"] - x["events"][0][0] for x, y in pairs if y["steps"] < 1000]
            effect.update(
                reference_short=len(before),
                within_100=sum(b <= 100 for b in before),
                median_lead=float(np.median(before)) if before else None,
            )
        out[key] = effect
    return out


def grip(log, cases):
    estimates = []
    for c in cases:
        r = log[c]["walker"]
        if r["contact"] is None:
            continue
        _, _, initial, event = disturbance(c)
        condition = event if event and event["onset"] <= 405 else initial
        actual = condition.get("friction_scale", 1.0)
        m, low, _, _ = r["contact"]
        estimates.append(
            [abs(m - actual), abs(1 - actual), low > 0.35, actual < 1, r["choice"] == "shorter"]
        )
    a = np.array(estimates)
    if not len(a):
        return {"n": 0}
    return {
        "n": len(a),
        "error": float(a[:, 0].mean()),
        "unit_error": float(a[:, 1].mean()),
        "low": int(sum(a[:, 3])),
        "detected": int(a[:, 2] @ a[:, 3]),
        "false_positive": int(a[:, 2] @ (1 - a[:, 3])),
        "shorter": int(sum(a[:, 4])),
    }


def ablation(log, extra):
    # Each stratum is decided before these two specific variants can diverge.
    pairs = defaultdict(list)
    for c, controls in extra.items():
        w = log[c]["walker"]
        if w["events"]:
            early = w["events"][0][1] >= 14
            pairs["early" if early else "near"].append((w, controls["no_guard"]))
            if early:
                pairs["anticipation"].append((w, controls["no_early"]))
        if w["trip"] >= 0:
            for arm in ("no_route", "fixed_pitch", "short"):
                pairs[arm].append((w, controls[arm]))
        if w["choice"] != "stay":
            pairs[w["choice"]].append((w, controls["unchanged"]))
        if w["choice"] != controls["no_grip"]["choice"]:
            insist(w["contact"] == controls["no_grip"]["contact"], "different pre-contact evidence")
            pairs["grip_changed_decision"].append((w, controls["no_grip"]))
    return {k: gains(*zip(*v)) for k, v in pairs.items()}


def attribution(log, paths, best, extra):
    random = [c for c in log if c.trial < 4]
    assess = {"first_four": random, **best}
    return {
        "sensors": summarize(log),
        "budget": sensitivity(log, paths, best),
        "actions": {k: changes(log, g) for k, g in assess.items()},
        "decisions": ablation(log, extra),
        "contact": {
            k: grip(log, [c for c in random if k in ("all", c.family)]) for k in ("all", *FAMILIES)
        },
        "family": {
            k: changes(log, [c for c in best["median5"] if c.family == k]) for k in FAMILIES
        },
    }


if __name__ == "__main__":
    print(json.dumps(attribution(*verify()), indent=2, allow_nan=False))
