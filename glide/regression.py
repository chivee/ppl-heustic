"""Supplementary regressions. Compare to the actual candidate settings in trial."""

import csv
import json
import sys

from direct.score import insist
from glide.study import trial
from rescue.contest import RESULTS
from rescue.development.streams import cases
from rescue.development.transfer import Quiet


class Glide(Quiet):
    step = 380
    gradual = True
    maximum = 0.75


if __name__ == "__main__":
    if "--known" in sys.argv:
        for c, reference in list(cases())[:10]:
            rows = trial(c)
            insist(rows["median5"] == reference, "reference")
            print(json.dumps({"seed": c.seed, **rows["glide"]}))
    else:
        with (RESULTS / "nominal.csv").open() as f:
            baseline = list(csv.DictReader(f))
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "return", "steps", "outcome", "match"))
        for e, r in zip(Glide().evaluate(range(60040000, 60040256)), baseline, strict=True):
            insist(
                (e.seed, e.score, e.steps, e.outcome)
                == (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"]),
                "nominal",
            )
            out.writerow((e.seed, e.score, e.steps, e.outcome, 1))
