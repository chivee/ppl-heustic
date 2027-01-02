"""Compare the isolated Rescue branch to the same development and nominal seeds."""

import csv
import json
import sys

from causes.contest import disturbance
from direct.score import insist
from rescue.contest import RESULTS, run_candidate
from rescue.development.streams import cases
from rescue.policy import Rescue


class Reflex(Rescue):
    use_mass = False


if __name__ == "__main__":
    if "--known" in sys.argv:
        for c, _ in list(cases())[:10]:
            r = run_candidate(c.seed, disturbance(c), "no_mass")
            print(json.dumps({"seed": c.seed, **r}))
    else:
        with (RESULTS / "nominal.csv").open() as f:
            baseline = list(csv.DictReader(f))
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "return", "steps", "outcome", "match"))
        for e, r in zip(Reflex().evaluate(range(60040000, 60040256)), baseline, strict=True):
            insist(
                (e.seed, e.score, e.steps, e.outcome)
                == (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"]),
                "nominal",
            )
            out.writerow((e.seed, e.score, e.steps, e.outcome, 1))
