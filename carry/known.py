"""Check developed controls against the previously reported regressions."""

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from carry.policy import Smooth as Release

ROOT = Path(__file__).resolve().parents[1]


def run(row):
    from unittest.mock import patch

    from causes import world
    from estimator.study import setup

    spec = row["spec"]
    act = Release().start()
    with patch.object(world, "controller", return_value=act):
        result = world.simulate("impact", spec["seed"], (*setup(spec), None))
    return {"seed": spec["seed"], "applied": act.__self__.applied, **result}


if __name__ == "__main__":
    if "--known" in sys.argv:
        rows = [
            json.loads(line)
            for line in (ROOT / "estimator/results/development.jsonl").read_text().splitlines()
        ]
        with ProcessPoolExecutor(3) as pool:
            for r in pool.map(run, rows):
                print(json.dumps(r))
    else:
        ref = ROOT / "causes/results/nominal.csv"
        with ref.open() as f:
            rows = list(csv.DictReader(f))
        seeds = range(60040000, 60040256)
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "return", "steps", "outcome", "match"))
        for e, s, r in zip(Release().evaluate(seeds), seeds, rows, strict=True):
            if (e.seed, e.score, e.steps, e.outcome) != (
                s,
                float(r["return"]),
                int(r["steps"]),
                r["outcome"],
            ):
                raise ValueError(f"nominal regression on {s}")
            out.writerow((s, e.score, e.steps, e.outcome, 1))
