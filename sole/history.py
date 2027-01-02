"""Reproduce the exploratory decision rule on historical, in-sample cases."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from causes import world
from causes.contest import EXTRA
from direct.score import insist
from rescue.development.streams import cases
from sole.policy import Sole
from stride.regression import known

ROOT = Path(__file__).resolve().parents[1]


def run(c, mode):
    act = Sole().start()
    a = act.__self__
    a.mode = mode
    with patch.object(world, "controller", return_value=act):
        row = world.simulate("sole", c.seed, world.disturbance(c))
    return row, a


def play(c):
    row, a = run(c, "adaptive")
    return {"seed": c.seed, "family": c.family, **row, "choice": a.choice}


def develop(c):
    row, a = run(c, "adaptive")
    scores = {}
    for mode in ("stay", "shorter", "faster"):
        r, b = run(c, mode)
        insist(b.probe == a.probe, "branch mismatch")
        scores[mode] = r
    insist(row == scores[a.choice], "different action")
    true = world.disturbance(c)[3]
    return {
        "seed": c.seed,
        "family": c.family,
        "friction": true["friction_scale"],
        "mass": true["mass_scale"],
        "choice": a.choice,
        "probe": a.probe,
        "rows": scores,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--known", action="store_true")
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    if args.known or args.development:
        jobs = (
            [c for c, _ in list(cases())[10:298] if c.family in EXTRA]
            if args.development
            else list(known())
        )
        with ProcessPoolExecutor(2) as pool:
            for row in pool.map(develop if args.development else play, jobs):
                print(json.dumps(row, allow_nan=False), flush=True)
    else:
        with (ROOT / "stride/results/nominal.csv").open() as f:
            baseline = list(csv.DictReader(f))
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "return", "steps", "outcome", "match"))
        for e, r in zip(Sole().evaluate(range(60040000, 60040256)), baseline, strict=True):
            insist(
                (e.seed, e.score, e.steps, e.outcome)
                == (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"]),
                "nominal",
            )
            out.writerow((e.seed, e.score, e.steps, e.outcome, 1))
