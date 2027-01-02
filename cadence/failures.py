"""Post-hoc perturbation removals for the union of the nine failure points."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cadence.contest import run_candidate
from cadence.score import verify
from causes.contest import disturbance
from causes.score import broken
from direct.score import insist


def run(job):
    line, c, w = job
    noise, delay, physics, event = disturbance(c)
    insist(event is None, "expected the original perturbation families")
    out = {}

    def try_one(key, tape):
        r = run_candidate(c.seed, tape)
        out[key] = {k: r[k] for k in ("steps", "score", "opportunity", "events", "trip")}

    if np.any(delay):
        try_one("no_delay", (noise, np.zeros_like(delay), physics, None))
    if np.any(noise):
        for k, j in (("clean_height", 0), ("clean_pitch", 1), ("clean_all", slice(None))):
            y = noise.copy()
            y[:, j] = 0.0
            try_one(k, (y, delay, physics, None))
    for k in physics:
        try_one("default_" + k, (noise, delay, {**physics, k: 1.0}, None))
    return {
        "line": line,
        "seed": c.seed,
        "family": c.family,
        "observed_steps": w["steps"],
        "physics": physics,
        "delays_before_end": int(delay[: w["steps"]].sum()),
        "controls": out,
    }


if __name__ == "__main__":
    log, _, best, _ = verify()
    chosen = {c for g in best.values() for c in g}
    jobs = []
    for i, (c, r) in enumerate(log.items(), 1):
        if c in chosen and broken(r):
            w = r["walker"]
            insist(
                w["trip"] < 0 and not w["events"] and w["score"] == r["median5"]["score"],
                "unexpected action",
            )
            jobs.append((i, c, w))
    with ProcessPoolExecutor(2) as pool:
        print(json.dumps(list(pool.map(run, jobs)), indent=2, allow_nan=False))
