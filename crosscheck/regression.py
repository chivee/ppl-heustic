"""Check historical development cases and exact compatibility on clean seeds."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from balance.development.cache import archive, search
from blind.challenge import Case
from causes import world
from crosscheck.contest import run_candidate
from crosscheck.policy import Crosscheck
from direct.score import insist

ROOT = Path(__file__).resolve().parents[1]


def prior_cases():
    yield from archive()
    lines = {
        v["line"]
        for v in map(json.loads, (ROOT / "balance/results/failures.jsonl").read_text().splitlines())
    }
    for j, r in enumerate(search("balance"), 1):
        if j in lines:
            yield Case(**r["case"]), None


def cases():
    yield from prior_cases()
    lines = {
        r["line"]
        for r in map(json.loads, (ROOT / "outlook/results/failures.jsonl").read_text().splitlines())
    }
    for j, r in enumerate(search("outlook"), 1):
        if j in lines:
            yield Case(**r["case"]), None


def play(pair):
    c, _ = pair
    return {"seed": c.seed, "family": c.family, **run_candidate(c.seed, world.disturbance(c))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--known", action="store_true")
    args = p.parse_args()
    if args.known:
        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(play, cases()):
                print(json.dumps(row, allow_nan=False))
    else:
        with (ROOT / "inertia/results/nominal.csv").open() as f:
            baseline = list(csv.DictReader(f))
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "return", "steps", "outcome", "match"))
        for e, r in zip(Crosscheck().evaluate(range(60040000, 60040256)), baseline, strict=True):
            insist(
                (e.seed, e.score, e.steps, e.outcome)
                == (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"]),
                "nominal",
            )
            out.writerow((e.seed, e.score, e.steps, e.outcome, 1))
