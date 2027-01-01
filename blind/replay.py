"""Replay one logged case. Verify the entire search history before simulation."""
import argparse
from pathlib import Path

from blind.score import verify
from blind.challenge import FAMILIES, TARGETS
from blind.sim import simulate


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=("search", "attack", "random"))
    p.add_argument("family", choices=FAMILIES)
    p.add_argument("lane", type=int)
    p.add_argument("--target", choices=TARGETS, default="-")
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--directory", type=Path, default=Path("blind/results"))
    args = p.parse_args()
    records, *_ = verify(args.directory)
    key = (args.panel, args.family, args.target, args.lane, args.trial)
    match = [c for c in records if (c.panel, c.family, c.target, c.lane, c.trial) == key]
    if len(match) != 1:
        p.error("no such case, check target, lane and trial")
    case, = match
    print(case)
    replay = simulate(case)
    for name, outcome in replay.items():
        print(name, outcome)
    if replay != records[case]:
        raise SystemExit("episode mismatch")
    print("Exact match")
