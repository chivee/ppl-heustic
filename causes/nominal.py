"""Compare the new HL entry point against all public Walker2d seeds."""

import csv
import sys
from pathlib import Path

from causes.policy import Walker

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with (root / "blind/results/nominal.csv").open() as f:
        reference = [r for r in csv.DictReader(f) if r["method"] == "raw"]
    seeds = range(60040000, 60040256)
    trials = Walker().evaluate(seeds)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("seed", "return", "steps", "outcome", "match"))
    matches = 0
    for s, ep, ref in zip(seeds, trials, reference, strict=True):
        if s != ep.seed or s != int(ref["seed"]):
            raise ValueError("unexpected seed")
        match = (ep.score, ep.steps, ep.outcome) == (
            float(ref["return"]),
            int(ref["steps"]),
            ref["outcome"],
        )
        matches += match
        out.writerow((s, ep.score, ep.steps, ep.outcome, int(match)))
    print("exact matches", matches, "of", len(trials), file=sys.stderr)
    if matches != len(seeds):
        raise SystemExit("changed nominal outcomes")
