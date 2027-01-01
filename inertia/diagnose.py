"""Post-reveal diagnostics of every distinct selected witness, with fixed seeds."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from inertia.contest import tape
from inertia.score import broken, verify
from inertia.world import simulate


def analyze(c):
    noise, delay, physics = tape(c)
    settings = {
        "original": (noise, delay, physics),
        "clean_sensors": (np.zeros_like(noise), delay, physics),
    }
    if physics:
        settings["nominal_mass"] = (noise, delay, dict(physics, mass_scale=1.0))
        settings["nominal_friction"] = (noise, delay, dict(physics, friction_scale=1.0))
    if delay.any():
        settings["timely"] = (noise, np.zeros_like(delay), physics)
    result = {
        name: simulate("adaptive", c.seed, spec, trace=True) for name, spec in settings.items()
    }
    result["fixed"] = simulate("fixed", c.seed, settings["original"])
    result["previous"] = simulate("previous", c.seed, settings["original"])
    return result


if __name__ == "__main__":
    records, _, best, _, _ = verify()
    lines = {c: i for i, c in enumerate(records, 1)}
    cases = sorted(
        {c for group in best.values() for c in group if broken(records[c])}, key=lines.get
    )
    with ProcessPoolExecutor(2) as pool:
        for c, report in zip(cases, pool.map(analyze, cases), strict=True):
            old = records[c]["adaptive"]
            if any(report["original"][key] != v for key, v in old.items()):
                raise ValueError("score drift")
            row = dict(
                line=lines[c],
                seed=c.seed,
                family=c.family,
                physics=tape(c)[2],
                targets=[name for name in best if c in best[name]],
                rows=report,
            )
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))
