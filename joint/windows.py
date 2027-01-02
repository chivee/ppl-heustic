"""Descriptive: locate the difference between correction onset and removal.

Only the evaluator sees the timing of the offset. The controller is unchanged.
Replaying each selected method also checks its score against the original log.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from direct.score import insist
from joint.score import verify
from joint.study import METHODS, disturbance, measure


def replay(c):
    from causes.world import simulate
    from joint.policy import Joint, NoCorrection

    tape = disturbance(c)
    rows = {m: simulate(m, c.seed, tape) for m in METHODS[:3]}
    rows["uncorrected"] = measure(c, tape, NoCorrection)
    trace = []
    noise = tape[0]

    class Observed(Joint):
        def _act_one(self, obs, step):
            u = super()._act_one(obs, step)
            if self.follow:
                trace.append(
                    (
                        step,
                        self.probability,
                        *abs(noise[step, :2]),
                        *abs(noise[step, :2] - self.offset),
                    )
                )
            return u

    rows["joint"] = measure(c, tape, Observed)
    if c.family != "combined":
        return rows, None
    start = tape[3]["onset"] + int(150 * c.point[4]) - 75
    records = {"seed": c.seed, "start": start, "windows": {}}
    for name, lo, hi in (
        ("before", -40, 0),
        ("first", 0, 10),
        ("during", 10, 160),
        ("ending", 160, 170),
        ("later", 170, 210),
    ):
        segment = [x[1:] for x in trace if lo <= x[0] - start < hi]
        records["windows"][name] = {
            "frames": len(segment),
            "sums": np.sum(segment, axis=0).tolist() if segment else [0.0] * 5,
        }
    return rows, records


def report(entries):
    totals = {}
    for name in entries[0]["windows"]:
        cells = [r["windows"][name] for r in entries]
        n = sum(r["frames"] for r in cells)
        totals[name] = {
            "n": sum(r["frames"] > 0 for r in cells),
            "frames": n,
            "means": (np.sum([r["sums"] for r in cells], axis=0) / n).tolist() if n else None,
        }
    return {"pooled": totals, "entries": entries}


if __name__ == "__main__":
    log, picks = verify()
    entries = []
    with ProcessPoolExecutor(4) as pool:
        for c, (observed, record) in zip(picks, pool.map(replay, picks), strict=True):
            insist(observed == log[c], "selected trial changed")
            if record is not None:
                entries.append(record)
    print(json.dumps(report(entries), indent=2, allow_nan=False))
