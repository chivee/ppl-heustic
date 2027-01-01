"""Reproduce the six old failures and score paired mass ablations on them."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from direct.attack import merit, tape
from direct.score import verify
from inertia.world import simulate


def run(c):
    disturbance = tape(c)
    return {m: simulate(m, c.seed, disturbance, trace=m == "adaptive")
            for m in ("raw", "threshold", "previous", "fixed", "adaptive")}


if __name__ == "__main__":
    log, picks, _, _ = verify()
    cases = [c for c in picks if merit(log[c])[0]]
    if len(cases) != 6:
        raise ValueError("unexpected old failures")
    with ProcessPoolExecutor(4) as pool:
        for c, result in zip(cases, pool.map(run, cases), strict=True):
            for name in ("raw", "threshold", "direct"):
                if log[c][name] != result["previous" if name == "direct" else name]:
                    raise ValueError("old result mismatch")
            print(json.dumps(dict(case=asdict(c), physics=tape(c)[2], rows=result),
                             separators=(",", ":"), allow_nan=False))
