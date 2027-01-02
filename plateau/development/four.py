"""Individual matched perturbation removals on the original four development cases."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

import numpy as np

from causes.contest import CONTROLS
from causes.world import disturbance, simulate
from direct.score import insist
from plateau.contest import RESULTS, run_candidate
from plateau.regression import cases


def study(c):
    tape = disturbance(c)
    noise, delay, physics, switch = tape
    insist(switch is None, "unexpected mid-run change")
    controls = {k: simulate(k, c.seed, tape) for k in CONTROLS}
    outcomes = {}

    def evaluate(name, tape):
        w = run_candidate(c.seed, tape)
        outcomes[name] = {
            k: w[k] for k in ("score", "steps", "opportunity", "support", "events", "trip")
        }

    evaluate("observed", tape)
    plain = run_candidate(c.seed, tape, "no_guard")
    insist(
        plain["score"] == controls["median5"]["score"]
        and plain["steps"] == controls["median5"]["steps"],
        "other paths",
    )
    if np.any(delay):
        evaluate("timely", (noise, np.zeros_like(delay), physics, None))
    for j, channel in enumerate(("height", "pitch")):
        clean = noise.copy()
        clean[:, j] = 0.0
        evaluate("clean_" + channel, (clean, delay, physics, None))
    for key in physics:
        evaluate("default_" + key, (noise, delay, {**physics, key: 1.0}, None))
    return {
        "seed": c.seed,
        "family": c.family,
        "physics": physics,
        "delayed": int(delay.sum()),
        "controls": controls,
        "interventions": outcomes,
    }


if __name__ == "__main__":
    known = list(map(json.loads, (RESULTS / "known.jsonl").read_text().splitlines()))
    with ProcessPoolExecutor(2) as pool:
        data = list(pool.map(study, [c for c, _ in islice(cases(), 6, 10)]))
    for d, w in zip(data, known[6:10], strict=True):
        insist(
            d["seed"] == w["seed"]
            and all(w[k] == v for k, v in d["interventions"]["observed"].items()),
            "history changed",
        )
    print(json.dumps(data, indent=2, allow_nan=False))
