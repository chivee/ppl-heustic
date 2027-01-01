"""Confirm the new gate reproduces v0.4 and raw on every official seed."""
from pathlib import Path
import csv
from response.policy import CompensatedWalker

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with (root / "robust/results/nominal.csv").open() as f:
        ref = list(csv.DictReader(f))
    seeds = range(60040000, 60040256)
    for s, ep, row in zip(seeds, CompensatedWalker().evaluate(seeds), ref, strict=True):
        if (s, ep.seed, ep.score, ep.steps, ep.outcome, "1") != (
                int(row["seed"]), int(row["seed"]), float(row["return"]),
                int(row["steps"]), row["outcome"], row["match"]):
            raise ValueError(f"nominal mismatch {s}")
    print("256 exact matches")
