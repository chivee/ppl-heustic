"""Post-study diagnostic. Reconstruct probabilities on old Cadence histories only."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from direct.score import insist
from drive.policy import Drive


def estimate(job):
    line, mass, history = job
    act = Drive().start()
    for t, row in enumerate(history):
        u = act(row[:17].copy(), t)
        insist(np.array_equal(u, row[17:23]), "prefix changed")
    a = act.__self__
    insist(a.estimates is not None, "no historical decision")
    return {
        "line": line,
        "mass": mass,
        "probability": {name: p for name, (m, p) in a.estimates.items()},
    }


if __name__ == "__main__":
    z = np.load(Path(sys.argv[1]) / "data.npz")
    jobs = [(int(v[20]), float(v[1]), h) for v, h in zip(z["snap"], z["hist"], strict=True)]
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(estimate, jobs):
            print(json.dumps(r, separators=(",", ":"), allow_nan=False), flush=True)
