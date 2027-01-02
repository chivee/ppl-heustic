"""Check historical development cases and exact compatibility on clean seeds."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from blind.challenge import Case
from causes import world
from direct.score import insist
from rescue.development.streams import cases
from stride.policy import Stride

ROOT = Path(__file__).resolve().parents[1]


def known():
    yield from (c for c, _ in list(cases())[:10])
    lines = {
        r["line"]
        for r in map(json.loads, (ROOT / "rescue/results/failures.jsonl").read_text().splitlines())
    }
    for i, line in enumerate((ROOT / "rescue/results/search.jsonl").read_text().splitlines(), 1):
        if i in lines:
            yield Case(**json.loads(line)["case"])


def play(c):
    act = Stride().start()
    with patch.object(world, "controller", return_value=act):
        r = world.simulate("stride", c.seed, world.disturbance(c))
    a = act.__self__
    return {
        "seed": c.seed,
        "family": c.family,
        **r,
        "trip": a.trip,
        "mixture": a.mixed,
        "blend": a.blends,
        "conflict": a.conflicts,
        "posterior": a.using_pdf,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--known", action="store_true")
    args = p.parse_args()
    if args.known:
        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(play, known()):
                print(json.dumps(row, allow_nan=False))
    else:
        with (ROOT / "inertia/results/nominal.csv").open() as f:
            baseline = list(csv.DictReader(f))
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "return", "steps", "outcome", "match"))
        for e, r in zip(Stride().evaluate(range(60040000, 60040256)), baseline, strict=True):
            insist(
                (e.seed, e.score, e.steps, e.outcome)
                == (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"]),
                "nominal",
            )
            out.writerow((e.seed, e.score, e.steps, e.outcome, 1))
