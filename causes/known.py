"""The ten old counterexamples are regression cases. Never added to blind scores."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from blind.challenge import Case
from causes.world import controls, trial

ROOT = Path(__file__).resolve().parents[1]


def check(r):
    c = Case(**r["spec"])
    rows = trial(c) | controls(c)
    for k, m in (("adaptive", "release"), ("median5", "median5")):
        if r["rows"][k] != rows[m]:
            raise ValueError(f"changed reference {c.seed}, {k}")
    return {"seed": c.seed, "group": r["origin"], "family": c.family, "rows": rows}


if __name__ == "__main__":
    data = (ROOT / "estimator/results/development.jsonl").read_text().splitlines()
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(check, map(json.loads, data)):
            print(json.dumps(r, separators=(",", ":"), allow_nan=False))
