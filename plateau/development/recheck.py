"""Paired action experiments using only previously disclosed search logs."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from causes.contest import CONTROLS, disturbance
from crosscheck.score import verify as crosscheck
from direct.score import insist
from outlook.score import verify as outlook
from plateau.contest import run_candidate


def shifted(w):
    return w["evidence"] and w["trip"] < 0 and w["evidence"][0] <= 7


def task(c):
    # Replay the switch even when its fit would have rejected it.
    return run_candidate(c.seed, disturbance(c), arm="no_fit")


def record(log, paths, pool, include_pulses):
    work = [
        c
        for c, r in log.items()
        if shifted(r["walker"]) or (include_pulses and r["walker"]["events"])
    ]
    groups = defaultdict(list)
    changes = {}
    for c, a in zip(work, pool.map(task, work), strict=True):
        rows = log[c]
        w = rows["walker"]
        if shifted(w):
            insist(a["trip"] == 210 and a["evidence"] == w["evidence"], "changed prefix")
            insist(w["score"] == rows["median5"]["score"], "no baseline")
            fit = a["fit"]
            allow = fit[3] <= 3 and fit[4] <= 35
            delta = a["score"] - w["score"]
            changes[c] = (delta, delta if allow else 0.0, 0.0)
            groups["height." + c.family].append((delta, allow))
        else:
            insist(a["support"] and a["events"] in (w["events"], []), "alarm mismatch")
            insist(
                a["score"] == rows["walker" if a["events"] else "median5"]["score"],
                "changed action",
            )
            delta = w["score"] - rows["median5"]["score"]
            changes[c] = (0.0, 0.0, a["score"] - w["score"])
            groups["pulse." + w["opportunity"]].append((delta, bool(a["events"])))

    def describe(rows):
        return {
            "n": len(rows),
            "retained": sum(keep for _, keep in rows),
            "all_net": sum(x for x, _ in rows),
            "retained_net": sum(x for x, keep in rows if keep),
            "missed_wins": sum(int(not keep and x > 0) for x, keep in rows),
            "avoided_losses": sum(int(not keep and x < 0) for x, keep in rows),
        }

    def rerank(m, indices):
        def gap(c):
            base = log[c]["walker"]["score"] - log[c][m]["score"]
            return base + sum(changes.get(c, (0.0, 0.0, 0.0))[j] for j in indices)

        return sum(min(map(gap, p)) for p in paths[m]) / len(paths[m])

    output = {"actions": {k: describe(g) for k, g in sorted(groups.items())}}
    if include_pulses:
        modes = {"previous": [], "unconditional": [0], "fit": [1], "support": [2], "both": [1, 2]}
        output["fixed_paths"] = {
            m: {k: rerank(m, indices) for k, indices in modes.items()} for m in CONTROLS
        }
    return output


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        data = {
            name: record(*read()[:2], pool, pulses)
            for name, read, pulses in (
                ("crosscheck", crosscheck, True),
                ("outlook", outlook, False),
            )
        }
    print(json.dumps(data, indent=2, allow_nan=False))
