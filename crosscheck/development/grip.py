"""Matched alternatives under high grip on the historical median paths."""

import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from crosscheck import policy
from crosscheck.development.recheck import jobs, report, task
from direct.score import insist
from outlook.development.targets import Tune
from outlook.score import verify

ACTIONS = {"initial": (0.90, 0), "slower": (0.72, 0), "shorter": (0.90, 0.20), "both": (0.72, 0.20)}


def simulate(job):
    class Variant(policy.Crosscheck):
        use_projection = False

        def adjust(self):
            super().adjust()
            if self.choice == "hold" and self.belief[3] > 0.35:
                self.engine.plant = Tune(self.engine.plant.plant, *self.control)

    i, base = task(job)
    with patch.object(policy, "Crosscheck", Variant):
        if not base["projected"]:
            return i, {name: base for name in ACTIONS}
        # 'shorter' is the deployed projection. Reuse the same state of the
        # controller through the end of step 405 for the three other actions.
        results = {"shorter": base}
        for name, params in ACTIONS.items():
            if name != "shorter":
                Variant.control = params
                _, r = task(job)
                insist(r["contact"] == base["contact"], "changed observation window")
                results[name] = r
    return i, results


def describe(log, paths, rows):
    cases = list(log)

    def score(name):
        a = [(i, r[name]) for i, r in rows]
        selected = report(log, paths, a)["both"]
        delta = [
            r[name]["score"] - log[cases[i - 1]]["median5"]["score"]
            for i, r in rows
            if r["shorter"]["projected"]
        ]
        return {
            "affected": len(delta),
            "mean": np.mean(delta),
            "minimum": min(delta),
            "losses": sum(d < 0 for d in delta),
            "fixed": selected["all"],
            "surface": selected["per_family"]["surface"],
        }

    return {name: score(name) for name in ACTIONS}


if __name__ == "__main__":
    log, paths, *_ = verify()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(simulate, jobs(log, paths)))
    print(json.dumps(describe(log, paths, rows), indent=2, allow_nan=False))
