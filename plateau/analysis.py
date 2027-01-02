"""From source estimates to executed actions on the selected trajectories."""

import json
from collections import defaultdict

from balance.analysis import changes, gains
from causes.contest import FAMILIES
from crosscheck.analysis import corrections
from direct.score import insist
from outlook.analysis import contact, opportunities
from outlook.report import scalar
from plateau.score import verify
from rescue.selection import sensitivity
from stride.diagnostic import summarize as sensors


def ablation(log, extra):
    groups = defaultdict(list)
    for c, arms in extra.items():
        w = log[c]["walker"]

        def record(*names, w=w, arms=arms):
            for arm in names:
                groups[arm].append((w, arms[arm]))

        if w["fit"]:
            record("no_step", "no_fit")
        if w["support"]:
            record("no_support", "no_timing", "no_motion", "no_ground")
        if w["opportunity"]:
            record("no_value")
        if w["events"]:
            record("no_guard")
        if w["trip"] >= 0:
            record("no_route", "no_height", "no_speed", "short", "no_grip", "unchanged")
        if w["projected"]:
            record("no_projection")
        if w["choice"] != arms["no_grip"]["choice"]:
            insist(w["contact"] == arms["no_grip"]["contact"], "grip mismatch")
            groups["grip_changed_decision"].append((w, arms["no_grip"]))
    return {k: gains(*zip(*v)) for k, v in groups.items()}


def actions(log, cs):
    counts = defaultdict(list)
    for c in cs:
        w = log[c]["walker"]
        if w["fit"]:
            key = "phase" if w["trip"] >= 0 else "reject_height"
        elif w["support"]:
            key = w["opportunity"] + ("_accept" if w["events"] else "_decline")
        else:
            continue
        counts[key + "." + c.family].append((w, log[c]["median5"]))
    return {k: gains(*zip(*v)) for k, v in sorted(counts.items())}


def summarize(log, paths, best, extra):
    first = [c for c in log if c.trial < 4]
    groups = {"first_four": first, **best}
    return {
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
