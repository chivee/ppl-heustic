"""Estimation errors, actually applied corrections and their same-seed effects."""

import json
from collections import defaultdict

from balance.analysis import gains
from causes.contest import EXTRA, disturbance
from crosscheck.score import verify
from outlook.analysis import attribution
from outlook.report import scalar


def corrections(log):
    pairs = defaultdict(lambda: defaultdict(list))
    for c, r in log.items():
        if c.trial >= 4 or c.family not in EXTRA:
            continue
        a = r["walker"]
        noise, _, _, event = disturbance(c)
        for label, t in (
            ("after100", event["onset"] + 100),
            ("after250", event["onset"] + 250),
            ("600", 600),
            ("999", 999),
        ):
            if a["trip"] < 0 or t < a["trip"] or t >= a["steps"]:
                continue
            actual = noise[t, 1]
            raw = a["observations"][str(t)][6]
            shift, used = a["applied"][str(t)]
            pairs[c.family][label].append(
                {
                    "zero": abs(actual),
                    "raw": abs(raw - actual),
                    "used": abs(used - actual),
                    "height_detected": abs(shift) >= 0.015,
                    "nonzero": used != 0.0,
                }
            )

    def describe(rows):
        return {"n": len(rows), **{k: float(sum(r[k] for r in rows) / len(rows)) for k in rows[0]}}

    return {f: {k: describe(g) for k, g in groups.items()} for f, groups in pairs.items()}


def summarize(log, paths, best, extra):
    data = attribution(
        log, paths, best, {c: alt | {"fixed_pitch": alt["no_trim"]} for c, alt in extra.items()}
    )
    if "fixed_pitch" in data["decisions"]:
        data["decisions"]["no_trim"] = data["decisions"].pop("fixed_pitch")
    data["pitch"] = corrections(log)
    groups = defaultdict(list)
    for c, arms in extra.items():
        w = log[c]["walker"]
        if w["trip"] >= 0:
            groups["no_height"].append((w, arms["no_height"]))
            groups["no_refinement"].append((w, arms["no_refinement"]))
            if w["projected"]:
                groups["no_projection"].append((w, arms["no_projection"]))
        for mode, name in (("drop", "no_launch"), ("fold", "no_delivery")):
            if w["opportunity"] == mode:
                groups[name].append((w, arms[name]))
    for name, pairs in groups.items():
        data["decisions"][name] = gains(*zip(*pairs))
    return data


if __name__ == "__main__":
    print(json.dumps(summarize(*verify()), indent=2, default=scalar, allow_nan=False))
