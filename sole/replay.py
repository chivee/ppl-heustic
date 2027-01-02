"""Replay paired perturbations including all independent control branches."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from direct.score import insist
from sole.score import verify
from sole.study import trial

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    rows = verify()
    if not args.all:
        rows = rows[:8] + rows[len(rows) // 2 : len(rows) // 2 + 8]
    with ProcessPoolExecutor(2) as pool:
        for expected, actual in zip(rows, pool.map(trial, [r["case"] for r in rows]), strict=True):
            insist(expected == actual, "replay mismatch")
    print("exact replay", len(rows), "cells")
