"""Verify physical simulations without ever replacing any tournament score."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from inertia.run import RESULTS
from inertia.score import verify
from inertia.world import change, trial


def replay(folder, line=None, include_changes=False):
    log, _, best, _, changes = verify(folder)
    if line is not None:
        if not 1 <= line <= len(log):
            raise ValueError("line numbers start at one")
        cases = [list(log)[line - 1]]
    else:
        cases = list(dict.fromkeys(c for group in best.values() for c in group))
    total = 0
    with ProcessPoolExecutor(4) as pool:
        for c, scores in zip(cases, pool.map(trial, cases), strict=True):
            if scores != log[c]:
                raise ValueError(f"physics mismatch for {c}")
            if line is not None:
                print(c, scores)
            total += len(scores)
        if include_changes:
            jobs = (item["setting"] for item in changes)
            for item, scores in zip(changes, pool.map(change, jobs), strict=True):
                if scores != item["rows"]:
                    raise ValueError(f"switch mismatch for {item['setting']}")
                total += len(scores)
    return len(cases), total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--line", type=int)
    parser.add_argument("--changes", action="store_true")
    args = parser.parse_args()
    n, total = replay(RESULTS, args.line, args.changes)
    print("Exact match for", n, "search points and", total, "episodes in total")
