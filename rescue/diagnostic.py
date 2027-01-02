"""Estimate errors before the policies diverge, and on median-only histories."""

import json

import numpy as np

from causes.contest import FAMILIES
from direct.score import insist
from rescue.contest import RESULTS
from rescue.score import verify


def sensors(rows):
    if not rows:
        return {"n": 0}

    def errors(name, truth):
        return np.array([abs(r[name] - r[truth]) for r in rows])

    return {
        "n": len(rows),
        "mass": {k: errors(k, "mass").mean() for k in ("median", "mean")},
        "nominal_mass": np.mean([abs(1 - r["mass"]) for r in rows]),
        "mass_coverage": np.mean([abs(r["mean"] - r["mass"]) <= 2 * r["sd"] for r in rows]),
        "grip": errors("grip", "friction").mean(),
        "nominal_grip": np.mean([abs(1 - r["friction"]) for r in rows]),
        "pitch": {k: errors(k, "pitch_error").mean() for k in ("constant", "tracking")},
        "zero_pitch": np.mean([abs(r["pitch_error"]) for r in rows]),
    }


def relation(sample):
    if not sample:
        return {"n": 0}
    d = np.array([r["walker"]["score"] - r["median5"]["score"] for m, r in sample])
    return {
        "n": len(sample),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
        "mean": d.mean(),
        "sum": d.sum(),
        "walker_full": sum(r["walker"]["steps"] == 1000 for _, r in sample),
        "median_full": sum(r["median5"]["steps"] == 1000 for _, r in sample),
    }


def first(sample):
    def closer(row):
        f = row[0]["first"]
        scale = f["mass"] ** 0.82
        return abs(f["proposed"] - scale) < abs(f["scale"] - scale)

    result = {}
    for mode in ("reduce", "blend", "pulse", "none", "mass"):
        part = [
            p
            for p in sample
            if (p[0]["first"] or {"mode": "none"})["mode"]
            in (("reduce", "blend") if mode == "mass" else (mode,))
        ]
        result[mode] = relation(part)
        if mode in ("reduce", "blend", "mass") and part:
            result[mode].update(
                {
                    "sensors": sensors([m["first"] for m, r in part]),
                    "closer_to_physical_scale": relation([p for p in part if closer(p)]),
                    "other": relation([p for p in part if not closer(p)]),
                }
            )
    return result


def risk(sample):
    def match(m):
        return m["fold"] is not None and m["pulse"] >= 0 and 10 < m["fold"] - m["pulse"] < 30

    return {
        "n": len(sample),
        "fold": sum(m["fold"] is not None for m, _ in sample),
        "alerts": sum(m["pulse"] >= 0 for m, _ in sample),
        "match": sum(match(m) for m, _ in sample),
        "would_finish": sum(m["pulse"] >= 0 and m["steps"] == 1000 for m, _ in sample),
    }


def summarize(data):
    log, _, best, extra = data
    chosen = set(best["median5"])
    group = [c for c in log if c.trial < 4 or c in chosen]
    with (RESULTS / "measurements.jsonl").open() as f:
        records = dict(zip(group, map(json.loads, f), strict=True))
    for c, r in records.items():
        insist(
            (r["seed"], r["family"], r["steps"], r["score"])
            == (c.seed, c.family, log[c]["median5"]["steps"], log[c]["median5"]["score"]),
            "wrong reference path",
        )
        insist(
            (r["first"]["step"] if r["first"] else -1) == log[c]["walker"]["first"],
            "wrong intervention",
        )
    initial = [(r, log[c]) for c, r in records.items() if c.trial < 4]
    targeted = [(records[c], log[c]) for c in best["median5"]]
    table = {}
    for family in FAMILIES:
        part = [m for m, _ in initial if m["family"] == family]
        table[family] = {}
        for key in ("104", "onset+100", "onset+250"):
            values = []
            for m in part:
                t = 104 if key == "104" else m["onset"] + int(key.split("+")[-1])
                if str(t) in m["records"]:
                    values.append(m["records"][str(t)])
            table[family][key] = sensors(values)
    alerts = [
        (records[c], {"walker": r["no_mass"], "median5": log[c]["median5"]})
        for c, r in extra.items()
        if records[c]["pulse"] >= 0
    ]
    return {
        "sensors": table,
        "first_four": first(initial),
        "median_target": first(targeted),
        "risk_first_four": risk(initial),
        "risk_median_target": risk(targeted),
        "pulse_only_ablation_on_alert": relation(alerts),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(verify()), indent=2, allow_nan=False))
