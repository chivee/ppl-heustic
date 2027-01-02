"""Counterfactual interventions on already-fixed trajectories. No new ranking search."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from balance.analysis import gains
from causes.contest import TARGETS, disturbance, rank
from direct.score import insist
from outlook.contest import RESULTS, run_candidate
from outlook.score import audit, verify


def jobs(log):
    for i, (c, r) in enumerate(log.items(), 1):
        w = r["walker"]
        if w["opportunity"] and not w["events"]:
            yield i, c, "no_value", r
        elif w["evidence"] and w["trip"] < 0:
            yield i, c, "no_stability", r


def simulate(job):
    i, c, arm, _r = job
    a = run_candidate(c.seed, disturbance(c), arm)
    return {"line": i, "arm": arm, "result": a}


def check(job, alternative, extra):
    i, c, arm, r = job
    insist(alternative["line"] == i and alternative["arm"] == arm, "wrong alternative")
    w = r["walker"]
    a = alternative["result"]
    if arm == "no_value":
        insist(
            a["opportunity"] == w["opportunity"] and a["events"] and a["trip"] < 0,
            "different alarm",
        )
    else:
        insist(a["evidence"] == w["evidence"] and a["trip"] == 210, "different gait opportunity")
    if c.trial == 0:
        audit(c, arm, a, r)
        insist(a == extra[c][arm], "ablation mismatch")
    insist(1 <= a["steps"] <= 1000 and np.isfinite(a["score"]), "invalid result")
    return a


def summarize(log, paths, best, extra, alternatives):
    # Every accepted correction and every accepted phase branch already
    # has a matched no-action control in median5.
    any_action = {}
    for job, alternative in zip(jobs(log), alternatives, strict=True):
        any_action[job[1]] = check(job, alternative, extra)
    arms = ("walker", "never", "no_value", "no_stability", "always")
    fixed = {}
    for arm in arms:
        modified = {}
        for c, r in log.items():
            a = r["walker"]
            if arm == "never":
                a = r["median5"]
            elif c in any_action:
                ablation = "no_value" if a["opportunity"] else "no_stability"
                if arm in ("always", ablation):
                    a = any_action[c]
            modified[c] = r | {"walker": a}
        by_target = {}
        for name in TARGETS:
            picks = [max(path, key=lambda c: rank(modified[c], name)) for path in paths[name]]
            if arm == "walker":
                insist(picks == best[name], "wrong choice")
            by_target[name] = {
                m: np.mean([modified[c]["walker"]["score"] - log[c][m]["score"] for c in picks])
                for m in ("raw", "threshold", "median5")
            }
        fixed[arm] = by_target

    def groups(cases):
        pairs = defaultdict(list)
        for c in cases:
            a = log[c]["walker"]
            mode = a["opportunity"] or ("phase" if a["evidence"] else None)
            if mode is None:
                continue
            state = "vetoed" if c in any_action else "accepted"
            diff = (any_action.get(c, a), log[c]["median5"])
            pairs[mode + "_" + state].append(diff)
            pairs[("phase" if mode == "phase" else "pulse") + "_" + state + "_total"].append(diff)
        return {key: gains(*zip(*v)) for key, v in sorted(pairs.items())}

    return {
        "additional": len(any_action),
        "first_four": groups(c for c in log if c.trial < 4),
        "median5": groups(best["median5"]),
        "fixed_paths": fixed,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    data = verify()
    if p.parse_args().simulate:
        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(simulate, jobs(data[0])):
                print(json.dumps(row, separators=(",", ":"), allow_nan=False))
    else:
        with (RESULTS / "alternatives.jsonl").open() as stream:
            print(json.dumps(summarize(*data, map(json.loads, stream)), indent=2, allow_nan=False))
