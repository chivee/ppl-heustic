"""Post-hoc upper bounds for two complete action branches on the fixed proposal set."""

import json

import numpy as np

from causes.contest import disturbance
from loadguard.study import verify


def explain(log, selected):
    lines = {c: i for i, c in enumerate(log, 1)}

    def best(c):
        return max(log[c][m]["score"] for m in ("stride", "never"))

    def median(c):
        return log[c]["median5"]["score"]

    def mass(c):
        return float(disturbance(c)[2]["mass_scale"])

    def describe(group):
        return {
            "median5": np.mean([median(c) for c in group]),
            "true_mass_choice": np.mean(
                [log[c]["never" if mass(c) > 1.05 else "stride"]["score"] for c in group]
            ),
            "best_branch": np.mean([best(c) for c in group]),
            "best_minus_median": np.mean([best(c) - median(c) for c in group]),
            "wins": sum(best(c) > median(c) for c in group),
            "ties": sum(best(c) == median(c) for c in group),
            "losses": sum(best(c) < median(c) for c in group),
        }

    worst = [
        min((c for c in log if c.seed == s.seed), key=lambda c: best(c) - median(c))
        for s in selected
    ]
    return {
        "first_four": describe([c for c in log if c.trial < 4]),
        "selected": describe(selected),
        "reranked": describe(worst),
        "reranked_lines": [lines[c] for c in worst],
        "different_returns": [
            {
                "line": lines[c],
                "seed": c.seed,
                "truth": mass(c),
                "estimates": log[c]["guard"]["mass"],
                "difference": log[c]["guard"]["score"] - log[c]["short_gate"]["score"],
            }
            for c in selected
            if log[c]["guard"]["score"] != log[c]["short_gate"]["score"]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(explain(*verify()), indent=2, allow_nan=False))
