"""Decompose changes on the original trajectories, preserving the unit of selection."""

import json
from collections import defaultdict

from balance.analysis import changes, gains
from causes.contest import FAMILIES, disturbance
from direct.score import insist
from outlook.score import verify
from rescue.selection import sensitivity
from stride.diagnostic import summarize


def opportunities(log, cases):
    counts = defaultdict(int)
    for c in cases:
        w = log[c]["walker"]
        if w["opportunity"]:
            counts[w["opportunity"] + ("_accept" if w["events"] else "_veto")] += 1
        elif w["evidence"]:
            var, z = w["evidence"]
            if w["trip"] >= 0:
                counts["phase_" + w["choice"]] += 1
            elif var > 7 and z > 0.02:
                counts["both_veto"] += 1
            else:
                counts["noise_veto" if var > 7 else "height_veto"] += 1
        else:
            counts["other"] += 1
    return dict(sorted(counts.items()))


def contact(log, cases):
    records = []
    for c in cases:
        r = log[c]["walker"]
        if r["contact"] is None:
            continue
        _, _, initial, event = disturbance(c)
        phys = event if event and event["onset"] <= 405 else initial
        truth = phys.get("friction_scale", 1.0)
        m, low, _, _ = r["contact"]
        records.append(
            (abs(m - truth), abs(1 - truth), low > 0.35, truth < 1, r["choice"] == "hold")
        )
    if not records:
        return {"n": 0}
    error, unit, pred, actual, hold = zip(*records, strict=True)
    return {
        "n": len(records),
        "error": sum(error) / len(records),
        "unit_error": sum(unit) / len(records),
        "low": sum(actual),
        "detected": sum(a and b for a, b in zip(pred, actual)),
        "false_positive": sum(a and not b for a, b in zip(pred, actual)),
        "hold": sum(hold),
    }


def ablation(log, extra):
    groups = defaultdict(list)
    for c, others in extra.items():
        a = log[c]["walker"]
        if a["opportunity"]:
            groups["value"].append((a, others["no_value"]))
        if a["events"]:
            groups["pulse"].append((a, others["no_guard"]))
        if a["evidence"]:
            groups["stability"].append((a, others["no_stability"]))
        if a["trip"] >= 0:
            for arm in ("no_route", "short", "fixed_pitch", "no_speed", "no_grip", "unchanged"):
                groups[arm].append((a, others[arm]))
        if a["choice"] != others["no_grip"]["choice"]:
            insist(a["contact"] == others["no_grip"]["contact"], "changed evidence")
            groups["grip_changed_decision"].append((a, others["no_grip"]))
    return {k: gains(*zip(*v)) for k, v in groups.items()}


def attribution(log, paths, best, extra):
    first = [c for c in log if c.trial < 4]
    assess = {"first_four": first, **best}
    return {
        "actions": {name: changes(log, cases) for name, cases in assess.items()},
        "opportunities": {name: opportunities(log, cases) for name, cases in assess.items()},
        "family": {
            k: changes(log, [c for c in best["median5"] if c.family == k]) for k in FAMILIES
        },
        "decisions": ablation(log, extra),
        "sensors": summarize(log),
        "contact": {
            k: contact(log, [c for c in first if k in ("all", c.family)])
            for k in ("all", *FAMILIES)
        },
        "budget": sensitivity(log, paths, best),
    }


if __name__ == "__main__":
    print(json.dumps(attribution(*verify()), indent=2, allow_nan=False))
