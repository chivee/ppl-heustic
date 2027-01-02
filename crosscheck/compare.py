"""Match the earlier Outlook policy on the frozen median attacker's exact proposals."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from balance.analysis import gains
from causes.contest import disturbance
from crosscheck.contest import RESULTS
from crosscheck.score import verify
from direct.score import insist
from outlook.contest import run_candidate
from outlook.report import scalar


def switch(row):
    if row["trip"] >= 0:
        return "no_refinement"
    return {"drop": "no_launch", "fold": "no_delivery"}.get(row["opportunity"])


def jobs(log, paths):
    included = {c for path in paths["median5"] for c in path}
    for i, (c, r) in enumerate(log.items(), 1):
        if c in included and switch(r["walker"]):
            yield i, c


def task(pair):
    i, c = pair
    return {"line": i, "outlook": run_candidate(c.seed, disturbance(c))}


def summarize(log, paths, best, extra, rows):
    previous = {}
    for (i, c), entry in zip(jobs(log, paths), rows, strict=True):
        insist(i == entry["line"], "wrong fixed point")
        w = entry["outlook"]
        key = switch(log[c]["walker"])
        if c in extra:
            control = extra[c][key]
            insist(w == {k: control[k] for k in w}, "not equivalent to previous policy")
        previous[c] = w

    def gap(c, mode):
        x = log[c]["walker"]
        if c in previous and mode in (switch(x), "outlook"):
            x = previous[c]
        return x["score"] - log[c]["median5"]["score"]

    def attack(mode):
        points = [min(path, key=lambda c: gap(c, mode)) for path in paths["median5"]]
        if mode == "crosscheck":
            insist(points == best["median5"], "selection changed")
        diffs = [gap(c, mode) for c in points]
        return {
            "mean": sum(diffs) / len(diffs),
            "worst": min(diffs),
            "ahead": sum(v > 0 for v in diffs),
            "behind": sum(v < 0 for v in diffs),
        }

    groups = defaultdict(list)
    for c in best["median5"]:
        if c in previous:
            w = log[c]["walker"]
            groups[switch(w)].append((w, previous[c]))
    return {
        "matched": len(previous),
        "selected": {k: gains(*zip(*g)) for k, g in groups.items()},
        "fixed_paths": {
            m: attack(m)
            for m in ("outlook", "no_refinement", "no_delivery", "no_launch", "crosscheck")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    data = verify()
    if p.parse_args().simulate:
        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(task, jobs(*data[:2])):
                print(json.dumps(row, separators=(",", ":"), allow_nan=False))
    else:
        with (RESULTS / "matched.jsonl").open() as stream:
            print(
                json.dumps(
                    summarize(*data, map(json.loads, stream)),
                    indent=2,
                    default=scalar,
                    allow_nan=False,
                )
            )
