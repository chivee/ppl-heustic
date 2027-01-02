"""Reconstruct the joint-offset pilot on the 72 released carry attack points."""

import json
from concurrent.futures import ProcessPoolExecutor

from carry.score import verify
from joint.policy import Joint, NoCorrection
from joint.study import disturbance, measure


class NoScale(Joint):
    power = 0.0


def replay(c):
    tape = disturbance(c)
    return {
        "family": c.family,
        "seed": c.seed,
        "rows": {cls.__name__: measure(c, tape, cls) for cls in (Joint, NoScale, NoCorrection)},
    }


if __name__ == "__main__":
    _, picks = verify()
    with ProcessPoolExecutor(2) as pool:
        for row in pool.map(replay, picks):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))
