"""Verify the full selection path and re-run fresh breaks or a specific trial."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from robust.challenge import FAMILIES, merit
from robust.run import simulate
from robust.score import verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--panel", choices=["search", "fresh"], default="fresh")
    args = parser.parse_args()
    records, _, fresh = verify()
    if args.family is None:
        trials = [c for c in fresh if merit(records[c])[0]]
    else:
        trials = [c for c in records if (c.panel, c.family, c.lane, c.trial) ==
                  (args.panel, args.family, args.lane, args.trial)]
        if len(trials) != 1:
            parser.error("unknown case")
    with ProcessPoolExecutor(4) as pool:
        for c, rows in zip(trials, pool.map(simulate, trials), strict=True):
            if records[c] != rows:
                raise RuntimeError(f"replay mismatch at {c}")
            print(c.family, c.lane, c.trial, c.seed, rows["full"])
    print("exact matches", len(trials))
