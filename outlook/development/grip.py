"""Evaluate the same phase prefix with three alternative targets on strong grip."""

import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from balance.score import verify
from direct.score import insist
from outlook import policy
from outlook.development.recheck import jobs, summarize, task

TARGETS = (1.3, 0.9, 0.45)


def evaluate(job):
    class Intervention(policy.Outlook):
        def adjust(self):
            super().adjust()
            # Recover the first draft's rule on high-grip observations.
            if (
                self.choice != "stay"
                and self.belief[3] > 0.35
                and abs(self.pitch) <= 0.025
                and self.belief[1] <= 0.35
            ):
                self.engine.plant.speed = self.requested
                self.choice = "faster" if self.requested > 0.90 else "hold"
                changed.append(self.belief)

    with patch.object(policy, "Outlook", Intervention):
        alternatives = {}
        for speed in TARGETS:
            changed = []
            Intervention.requested = speed
            i, y = task(job)
            if not changed:
                insist(speed == TARGETS[0], "changed history")
                return i, {v: y for v in TARGETS}
            alternatives[speed] = y
    insist(
        all(y["contact"] == alternatives[1.3]["contact"] for y in alternatives.values()),
        "different posterior",
    )
    return i, alternatives


def report(log, paths, data):
    pairs = [(i, w) for i, w in data if w[1.3]["choice"] != w[0.9]["choice"]]
    cases = list(log)

    def detail(v):
        r = summarize(log, paths, ((i, a[v]) for i, a in data))
        by_family = {}
        for family in sorted({cases[i].family for i, _ in pairs}):
            ds = [
                a[v]["score"] - log[cases[i]]["median5"]["score"]
                for i, a in pairs
                if cases[i].family == family
            ]
            by_family[family] = {
                "n": len(ds),
                "mean": sum(ds) / len(ds),
                "worst": min(ds),
                "below_minus500": sum(y < -500 for y in ds),
            }
        return {"fixed": r["all"], "affected": by_family}

    return {str(v): detail(v) for v in TARGETS}


if __name__ == "__main__":
    log, paths, *_ = verify()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(evaluate, jobs(log, paths)))
    print(json.dumps(report(log, paths, rows), indent=2, allow_nan=False))
