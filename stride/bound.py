"""Post-reveal ceiling for selecting one of two complete policies on recorded paths."""

import json

import numpy as np

from causes.contest import CONTROLS, FAMILIES, LANES
from direct.score import insist
from stride.score import verify


def ceiling(log, paths, best):
    out = {}
    for name in CONTROLS:

        def delta(c, m, name=name):
            return log[c][m]["score"] - log[c][name]["score"]

        gaps = np.array(
            [[[delta(c, m) for m in ("walker", "median5")] for c in path] for path in paths[name]]
        )
        chosen = np.array([delta(c, "walker") for c in best[name]])
        floor = gaps.min(axis=1)
        insist(np.array_equal(chosen, floor[:, 0]), "different attack")
        ideal = gaps.max(axis=2)
        minimum = ideal.min(axis=1)
        insist(np.all(minimum >= floor.max(axis=1)), "invalid bound")
        if name == "median5":
            insist(np.array_equal(minimum, chosen.clip(min=0)), "inconsistent ties")
        out[name] = {
            "stride": chosen.mean(),
            "median5": floor[:, 1].mean(),
            "best_policy_before_attack": floor.max(axis=1).mean(),
            "best_policy_per_proposal": minimum.mean(),
            "positive": int((minimum > 0).sum()),
            "zero": int((minimum == 0).sum()),
            "negative": int((minimum < 0).sum()),
            "by_family": dict(zip(FAMILIES, minimum.reshape(-1, LANES).mean(1), strict=True)),
            "original_negative_contribution": chosen.clip(max=0).mean(),
            "original_shortfalls_over_3000": int((chosen < -3000).sum()),
            "median_original_gap": np.median(chosen),
            "by_budget": np.minimum.accumulate(ideal, axis=1).mean(0).tolist(),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(ceiling(*verify()[:3]), indent=2, allow_nan=False))
