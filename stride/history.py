"""Mechanism checks for the four original cases. In-sample, separate from the attack."""

import json
from concurrent.futures import ProcessPoolExecutor

from causes.contest import disturbance
from direct.score import insist
from stride.contest import RESULTS, ablate, run_candidate
from stride.regression import known


def measure(c):
    tape = disturbance(c)
    noise, delay, physics, _ = tape
    active = run_candidate(c.seed, tape, trace=True)
    return {
        "seed": c.seed,
        "family": c.family,
        "mass": physics.get("mass_scale", 1.0),
        "friction": physics.get("friction_scale", 1.0),
        "delay": delay.mean(),
        "pitch_mean": noise[:, 1].mean(),
        "pitch_sd": noise[:, 1].std(),
        "walker": active,
        "ablations": ablate(c),
        "pitch_samples": {t: float(noise[int(t), 1]) for t in active["observations"]},
    }


def check(rows):
    outcomes = list(map(json.loads, (RESULTS / "known.jsonl").read_text().splitlines()))
    for case, r in zip(outcomes[6:10], rows, strict=True):
        insist(case["seed"] == r["seed"] and case["family"] == r["family"], "case mismatch")
        for k in ("score", "steps", "trip", "mixture", "blend", "conflict", "posterior"):
            insist(r["walker"][k] == case[k], "history mismatch")
        insist(len(r["ablations"]) == 6, "missing branch")


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(measure, list(known())[6:10]))
    check(rows)
    print(json.dumps(rows, indent=2, allow_nan=False))
