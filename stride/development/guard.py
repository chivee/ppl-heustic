"""Post-reveal prototype. Only the actor is used for evaluating this new rule."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from causes.contest import disturbance
from direct.score import insist
from stride.contest import RESULTS
from stride.policy import Stride
from stride.regression import known
from stride.score import broken, verify


class LoadGuard(Stride):
    """Resolve the choice before Stride can switch at step 265."""

    def _begin(self, o):
        super()._begin(o)
        self.track_phase = True
        self.decision = None

    def _response(self, o, t):
        super()._response(o, t)
        if t == 250:
            v = self.mass.pdf
            self.decision = [float(v.mean), float(v.sd)]
            self.track_phase = v.mean <= 1.05


def sample(log, best):
    selected = set().union(*best.values())
    for i, c in enumerate(log, 1):
        if (c in selected and broken(log[c])) or (c.trial < 4 and c.family == "traction"):
            yield i, c
    for i, c in enumerate(known(), 1):
        yield -i, c


def play(item):
    from causes import world

    i, c = item
    act = LoadGuard().start()
    with patch.object(world, "controller", return_value=act):
        row = world.simulate("guard", c.seed, disturbance(c))
    a = act.__self__
    return {
        "line": i,
        "seed": c.seed,
        "family": c.family,
        "estimate": a.decision,
        "hold": not a.track_phase,
        **row,
    }


def analyze(log, paths, best, extra, rows, post):
    old = {
        x["seed"]: x for x in map(json.loads, (RESULTS / "known.jsonl").read_text().splitlines())
    }
    post = {r["line"]: r["rows"]["no_phase"] for r in post}
    panels = {"regression": [], "counterexamples": [], "random_traction": []}
    for (i, c), r in zip(sample(log, best), rows, strict=True):
        insist((r["line"], r["family"], r["seed"]) == (i, c.family, c.seed), "changed point")
        v = r["estimate"]
        insist((v is not None) == (r["steps"] > 250), "missing observation")
        insist(r["hold"] == (v is not None and v[0] > 1.05), "changed threshold")
        base = old[c.seed] if i < 0 else log[c]["walker"]
        reference = base
        if r["hold"]:
            reference = post.get(i)
            if i > 0 and c.trial == 0:
                reference = extra[c]["no_phase"]
        if reference is not None:
            insist(all(reference[k] == r[k] for k in ("steps", "score")), "unexpected trajectory")
        entry = (r, base)
        if i < 0:
            panels["regression"].append(entry)
        if i in post and broken(log[c]):
            panels["counterexamples"].append(entry)
        if i > 0 and c.trial < 4 and c.family == "traction":
            panels["random_traction"].append(entry)
            if v is not None:
                insist(v == base["observations"]["250"][1:3], "different estimate")

    def report(items):
        return {
            "n": len(items),
            "hold": sum(r["hold"] for r, b in items),
            "better": sum(r["score"] > b["score"] for r, b in items),
            "worse": sum(r["score"] < b["score"] for r, b in items),
            "stride": sum(b["score"] for r, b in items) / len(items),
            "mean": sum(r["score"] for r, b in items) / len(items),
            "full": sum(r["steps"] == 1000 for r, b in items),
            "solved": sum(r["steps"] >= 900 and r["score"] >= 4000 for r, b in items),
        }

    return {k: report(v) for k, v in panels.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--nominal", action="store_true")
    args = p.parse_args()
    if args.nominal:
        import csv
        import sys

        baseline = list(csv.DictReader((RESULTS / "nominal.csv").read_text().splitlines()))
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("seed", "return", "steps", "outcome", "match"))
        for e, r in zip(LoadGuard().evaluate(range(60040000, 60040256)), baseline, strict=True):
            insist(
                (e.seed, e.score, e.steps, e.outcome)
                == (int(r["seed"]), float(r["return"]), int(r["steps"]), r["outcome"]),
                "nominal",
            )
            out.writerow((e.seed, e.score, e.steps, e.outcome, 1))
    else:
        data = verify()
        if args.simulate:
            with ProcessPoolExecutor(1) as pool:
                for r in pool.map(play, sample(data[0], data[2])):
                    print(json.dumps(r, separators=(",", ":"), allow_nan=False), flush=True)
        else:

            def records(name):
                return map(json.loads, (RESULTS / name).read_text().splitlines())

            print(
                json.dumps(
                    analyze(*data, records("guard.jsonl"), records("posthoc.jsonl")),
                    indent=2,
                    allow_nan=False,
                )
            )
