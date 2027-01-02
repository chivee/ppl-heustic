"""Check historical development cases and exact compatibility on clean seeds."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from balance.development.cache import search
from blind.challenge import Case
from cadence.contest import run_candidate
from cadence.policy import Cadence
from causes import world
from direct.score import insist

ROOT = Path(__file__).resolve().parents[1]


def cases():
    from plateau.regression import cases as previous

    yield from previous()
    lines = {
        r["line"]
        for r in map(json.loads, (ROOT / "plateau/results/failures.jsonl").read_text().splitlines())
    }
    for j, r in enumerate(search("plateau"), 1):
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
        for e, r in zip(Cadence().evaluate(range(60040000, 60040256)), baseline, strict=True):
            insist(
                (e.seed, e.score, e.steps, e.outcome)
                == (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"]),
                "nominal",
            )
            out.writerow((e.seed, e.score, e.steps, e.outcome, 1))
