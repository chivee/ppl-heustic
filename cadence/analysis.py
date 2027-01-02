"""From source estimates to executed actions on the selected trajectories."""

import json
from collections import defaultdict

from balance.analysis import changes, gains
from cadence.score import verify
from causes.contest import FAMILIES
from crosscheck.analysis import corrections
from direct.score import insist
from outlook.analysis import contact, opportunities
from outlook.report import scalar
from rescue.selection import sensitivity
from stride.diagnostic import summarize as sensors


def ablation(log, extra):
    groups = defaultdict(list)
    for c, arms in extra.items():
        w = log[c]["walker"]

        def record(*names, w=w, arms=arms):
            for arm in names:
                groups[arm].append((w, arms[arm]))

        if w["timing"]:
            record("no_alignment", "original")
        if w["trend"] is not None:
            record("no_trend")
        if w["fit"]:
            record("no_step")
        if w["events"]:
            record("no_guard")
        if w["trip"] >= 0:
            record("no_route", "no_height", "no_speed", "short", "no_grip")
        if w["choice"] != arms["no_grip"]["choice"]:
            insist(w["contact"] == arms["no_grip"]["contact"], "grip mismatch")
            groups["grip_changed_decision"].append((w, arms["no_grip"]))
    return {k: gains(*zip(*v)) for k, v in groups.items()}


def reason(w):
    if w["timing"] is None or w["events"] or w["trip"] >= 0:
        return None
    if w["opportunity"] == "drop":
        return "drop"
    from cadence.model import LOG_THREE

    lag = w["timing"][2] > LOG_THREE
    drift = w["trend"] is not None and w["trend"] > LOG_THREE
    insist(lag or drift, "missing evidence")
    return "both" if lag and drift else ("lag" if lag else "drift")


def actions(log, cs):
    counts = defaultdict(list)
    for c in cs:
        w = log[c]["walker"]
        if w["timing"] is None:
            continue
        key = reason(w) or ("pulse" if w["events"] else "phase")
        counts[key + "." + c.family].append((w, log[c]["median5"]))
    return {k: gains(*zip(*v)) for k, v in sorted(counts.items())}


def check_timing(log, cs):
    # Labels are evaluated offline only. Use the first 209 executed commands
    # that precede the route decision. A timing flag is model evidence,
    # not necessarily a causal diagnosis of the gait outcome.
    from cadence.model import LOG_THREE
    from causes.contest import disturbance

    groups = defaultdict(list)
    for c in cs:
        w = log[c]["walker"]
        if w["timing"] is None or w["opportunity"] is not None:
            continue
        observed = float(disturbance(c)[1][:209].mean())
        p, _, bf = w["timing"]
        groups["lag" if observed else "timely"].append(
            (observed, p, bf > LOG_THREE, reason(w) is not None)
        )

    def measure(g):
        return {
            "n": len(g),
            "label": sum(x[0] for x in g) / len(g),
            "estimate": sum(x[1] for x in g) / len(g),
            "flags": sum(int(x[2]) for x in g),
            "declined": sum(int(x[3]) for x in g),
        }

    return {k: measure(g) for k, g in groups.items()}


def summarize(log, paths, best, extra):
    first = [c for c in log if c.trial < 4]
    groups = {"first_four": first, **best}
    return {
        "timing": {k: check_timing(log, g) for k, g in groups.items()},
        "actions": {k: changes(log, g) for k, g in groups.items()},
        "opportunities": {k: opportunities(log, g) for k, g in groups.items()},
        "new_decisions": {k: actions(log, g) for k, g in groups.items()},
        "family": {
            f: changes(log, [c for c in best["median5"] if c.family == f]) for f in FAMILIES
        },
        "decisions": ablation(log, extra),
        "sensors": sensors(log),
        "pitch": corrections(log),
        "contact": {
            k: contact(log, [c for c in first if k in ("all", c.family)])
            for k in ("all", *FAMILIES)
        },
        "budget": sensitivity(log, paths, best),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(*verify()), indent=2, default=scalar, allow_nan=False))
