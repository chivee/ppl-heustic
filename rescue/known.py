"""Regressions on previously released seeds. Excluded from blind statistics."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from rescue.development.streams import cases
from rescue.policy import ROOT, Rescue


def play(c):
    from causes import world

    act = Rescue().start()
    with patch.object(world, "controller", return_value=act):
        r = world.simulate("rescue", c.seed, world.disturbance(c))
    p = act.__self__
    return {
        "seed": c.seed,
        **r,
        "blend": p.blends,
        "reduce": p.reductions,
        "grip": p.grip_adjustments,
        "start": p.start_pulse,
    }


if __name__ == "__main__":
    if "--known" in sys.argv:
        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(play, [c for c, _ in list(cases())[:10]]):
                print(json.dumps(row))
    else:
        import csv

        with (ROOT.parent / "causes/results/nominal.csv").open() as f:
            baseline = list(csv.DictReader(f))
        seeds = range(60040000, 60040256)
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "return", "steps", "outcome", "match"))
        for e, r in zip(Rescue().evaluate(seeds), baseline, strict=True):
            if (e.seed, e.score, e.steps, e.outcome) != (
                int(r["seed"]),
                float(r["return"]),
                int(r["steps"]),
                r["outcome"],
            ):
                raise ValueError(e.seed)
            out.writerow((e.seed, e.score, e.steps, e.outcome, 1))
