"""Paired EnvPool comparison on the original public HL seeds, including falls."""
import csv
import sys

from envpool.mujoco.gym.heuristic import Walker2d
from blind.observer import WalkerPolicy


if __name__ == "__main__":
    seeds = range(60040000, 60040256)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("seed", "method", "return", "steps", "outcome"))
    for name, agent in (("raw", Walker2d()), ("release", WalkerPolicy())):
        episodes = agent.evaluate(seeds)
        for seed, ep in zip(seeds, episodes, strict=True):
            assert seed == ep.seed
            out.writerow((seed, name, ep.score, ep.steps, ep.outcome))
        print(name, sum(e.score for e in episodes) / len(episodes), file=sys.stderr)
