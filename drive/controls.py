"""Supplementary full-episode policies use no Drive prefix or branch state."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from causes.contest import CONTROLS
from direct.score import insist
from drive.contest import RESULTS, tape
from drive.score import arm, read


def controls(r):
    from causes.world import simulate

    c = r["case"]
    dist = tape(c)
    return {"case": c, "runs": {name: simulate(name, c["seed"], dist) for name in CONTROLS}}


def report(rows, other):
    for r, s in zip(rows, other, strict=True):
        insist(r["case"] == s["case"], "case")
    table = {"recent": [r["scores"][arm(r, "recent")] for r in rows]}
    for name in CONTROLS:
        table[name] = [r["runs"][name] for r in other]

    def group(selection):
        result = {}
        for name, records in table.items():
            y = np.array([r["score"] for r in records])[selection]
            if name == "recent":
                proposed = y
            result[name] = {
                "return": float(y.mean()),
                "gap": float((proposed - y).mean()),
                "full": int(sum(np.array([r["steps"] == 1000 for r in records])[selection])),
                "wins": int((proposed > y).sum()),
                "losses": int((proposed < y).sum()),
            }
        return result

    half = len(rows) // 2
    return {"A": group(slice(half)), "B": group(slice(half, None)), "pooled": group(slice(None))}


if __name__ == "__main__":
    rows = read()
    if "--run" in sys.argv:
        with ProcessPoolExecutor(4) as workers:
            for r in workers.map(controls, rows):
                print(json.dumps(r, allow_nan=False, separators=(",", ":")), flush=True)
    else:
        other = list(map(json.loads, (RESULTS / "controls.jsonl").read_text().splitlines()))
        print(json.dumps(report(rows, other), allow_nan=False, indent=2))
