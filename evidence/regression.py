"""Optional development regression for Quick. No effect on the active tournament."""

import json
import subprocess
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv

from evidence.model import Quick
from evidence.study import rollout
from estimator.study import setup, rollout as earlier_rollout

ROOT = Path(__file__).resolve().parents[1]


def run_known(record):
    spec = record["spec"]
    if earlier_rollout(spec, setup(spec), "adaptive") != record["rows"]["adaptive"]:
        raise ValueError("old case mismatch")
    return dict(
        seed=spec["seed"],
        origin=record["origin"],
        adaptive=record["rows"]["adaptive"],
        quick=rollout(spec, setup(spec), "quick"),
    )


if __name__ == "__main__" and "--known" in sys.argv:
    records = [
        json.loads(line)
        for line in (ROOT / "estimator/results/development.jsonl").read_text().splitlines()
    ]
    with ProcessPoolExecutor(3) as pool:
        known = list(pool.map(run_known, records))
    print(json.dumps(known, allow_nan=False))

elif __name__ == "__main__":
    env = os.environ.copy()
    env.pop("NPY_DISABLE_CPU_FEATURES", None)
    known = json.loads(
        subprocess.check_output([sys.executable, "-m", "evidence.regression", "--known"], env=env)
    )
    with (ROOT / "inertia/results/nominal.csv").open() as f:
        refs = list(csv.DictReader(f))
    episodes = Quick().evaluate(range(60040000, 60040256))
    episodes = list(episodes)
    mismatch = [
        dict(
            seed=e.seed,
            expected=float(r["return"]),
            observed=e.score,
            steps=e.steps,
            outcome=e.outcome,
        )
        for e, r in zip(episodes, refs, strict=True)
        if (e.seed, e.score, e.steps, e.outcome)
        != (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"])
    ]
    matches = sum(
        (e.seed, e.score, e.steps, e.outcome)
        == (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"])
        for e, r in zip(episodes, refs, strict=True)
    )
    print(
        json.dumps(
            dict(matches=matches, mismatches=mismatch, known=known), indent=2, allow_nan=False
        )
    )
