"""Post-selection interventions. Only replay originally selected seeds and tapes."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from causes.contest import FAMILIES, disturbance
from causes.score import broken
from direct.score import insist
from stride.contest import ARMS, RESULTS, ablate
from stride.score import audit, verify


def panels(log, best):
    chosen = set().union(*best.values())
    failures = [c for c, r in log.items() if c in chosen and broken(r)]
    return {"failures": failures, "median5": best["median5"]}


def cases(log, best):
    subset = set().union(*panels(log, best).values())
    return {i: c for i, c in enumerate(log, 1) if c in subset}


def simulate(log, paths, best, extra):
    items = cases(log, best)
    with ProcessPoolExecutor(2) as pool:
        for (i, c), r in zip(items.items(), pool.map(ablate, items.values()), strict=True):
            if c in extra:
                insist(r == extra[c], "previous ablation")
            yield {"line": i, "rows": r}


def phase(row):
    if row["trip"] < 0:
        return "launch"
    elapsed = row["steps"] - row["trip"]
    if elapsed <= 60:
        return "within_60"
    if elapsed <= 120:
        return "within_120"
    return "later"


def analyze(log, paths, best, extra, lines):
    new = {}
    for (i, c), entry in zip(cases(log, best).items(), lines, strict=True):
        r = entry["rows"]
        insist(entry["line"] == i and set(r) == set(ARMS), "selection mismatch")
        if c in extra:
            insist(r == extra[c], "inconsistent ablation")
        for arm, row in r.items():
            audit(
                c,
                arm,
                row,
                {"walker": {"observations": {}} | log[c]["walker"], "median5": log[c]["median5"]},
            )
        new[c] = r

    def summarize(cs):
        data = [log[c] | new[c] for c in cs]
        methods = ("walker", "median5", *ARMS)
        return {
            "n": len(cs),
            "seeds": len({c.seed for c in cs}),
            "stages": dict(Counter(phase(r["walker"]) for r in data if broken(r))),
            "methods": {
                m: {
                    "mean": np.mean([r[m]["score"] for r in data]),
                    "full": sum(r[m]["steps"] == 1000 for r in data),
                    "at_least_900_and_4000": sum(
                        r[m]["steps"] >= 900 and r[m]["score"] >= 4000 for r in data
                    ),
                    "better": sum(r[m]["score"] > r["walker"]["score"] for r in data),
                }
                for m in methods
            },
            "best_binary": np.mean(
                [max(r["walker"]["score"], r["median5"]["score"]) for r in data]
            ),
        }

    def choose(groups):
        return {k: summarize(cs) for k, cs in groups.items() if cs}

    metrics = {}
    groups = panels(log, best)
    for name, cs in groups.items():
        metrics[name] = summarize(cs) | {
            "family": choose({k: [c for c in cs if c.family == k] for k in FAMILIES})
        }
    early = [c for c in groups["failures"] if log[c]["walker"]["trip"] < 0]
    late = [c for c in groups["failures"] if log[c]["walker"]["trip"] >= 0]
    metrics["stage"] = choose({"launch": early, "phase": late})
    metrics["source"] = {}
    for c in groups["failures"]:
        noise, delay, physical, event = disturbance(c)
        world = event or physical
        w = log[c]["walker"]
        metrics["source"][str(list(log).index(c) + 1)] = {
            "family": c.family,
            "stage": phase(w),
            "mass": world.get("mass_scale", 1.0),
            "friction": world.get("friction_scale", 1.0),
            "delay": float(delay[: w["steps"]].mean()),
            "pitch_rms": np.sqrt(np.mean(noise[: w["steps"], 1] ** 2)),
        }
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    args = p.parse_args()
    data = verify()
    if args.simulate:
        for r in simulate(*data):
            print(json.dumps(r, separators=(",", ":"), allow_nan=False), flush=True)
    else:
        rows = map(json.loads, (RESULTS / "posthoc.jsonl").read_text().splitlines())
        print(json.dumps(analyze(*data, rows), indent=2, allow_nan=False))
