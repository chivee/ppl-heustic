"""Replay exact logged points, retaining the selected seed and initial state."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from causes.contest import TARGETS
from causes.score import broken, verify
from direct.score import insist


def points(log, best):
    for i, c in enumerate(log, 1):
        targets = [t for t in TARGETS if c in best[t]]
        if targets and broken(log[c]):
            yield {
                "line": i,
                "seed": c.seed,
                "family": c.family,
                "targets": targets,
                "rows": log[c],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--line", type=int)
    group.add_argument("--all-selected", action="store_true")
    group.add_argument("--failures", action="store_true")
    args = p.parse_args()
    log, _, best, _ = verify()
    if args.failures:
        for r in points(log, best):
            print(json.dumps(r, separators=(",", ":"), allow_nan=False))
    else:
        from causes.world import trial

        cases = list(log)
        if args.line is not None:
            insist(1 <= args.line <= len(cases), "invalid line")
            subset = [cases[args.line - 1]]
        else:
            chosen = {c for seq in best.values() for c in seq}
            subset = [c for c in cases if c in chosen and (args.all_selected or broken(log[c]))]
        with ProcessPoolExecutor(4) as pool:
            for c, r in zip(subset, pool.map(trial, subset), strict=True):
                insist(r == log[c], f"changed return or trajectory length on {c}")
                if args.line:
                    print(json.dumps(r, indent=2))
        print("exact replay", len(subset), "points")
