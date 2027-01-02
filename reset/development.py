"""Reproduce the pilot on already published Joint attack selections."""

import json
from concurrent.futures import ProcessPoolExecutor

from joint.score import verify
from reset.policy import Reset
from reset.study import disturbance, observed


def play(c):
    return {"family": c.family, "seed": c.seed, "reset": observed(c, disturbance(c), Reset)}


if __name__ == "__main__":
    _, cases = verify()
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(play, cases):
            print(json.dumps(r, separators=(",", ":"), allow_nan=False))
