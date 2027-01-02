"""Where the comparison to the full baselines comes from, conditional on completion."""

import json

import numpy as np

from causes.contest import CONTROLS
from direct.score import insist
from drive.contest import RESULTS
from drive.score import arm, read


def tails(rows, controls):
    summary = {}
    for name in CONTROLS:
        gaps = []
        both = []
        for r, c in zip(rows, controls, strict=True):
            insist(r["case"] == c["case"], "unaligned")
            a = r["scores"][arm(r, "recent")]
            b = c["runs"][name]
            gaps.append(a["score"] - b["score"])
            both.append(a["steps"] == b["steps"] == 1000)
        d = np.array(gaps)
        m = np.array(both)
        summary[name] = {
            "median_gap": float(np.median(d)),
            "both_full": int(m.sum()),
            "gap_when_both_full": float(d[m].mean()),
            "gap_other": float(d[~m].mean()),
        }
    return summary


if __name__ == "__main__":
    controls = list(map(json.loads, (RESULTS / "controls.jsonl").read_text().splitlines()))
    print(json.dumps(tails(read(), controls), indent=2, allow_nan=False))
