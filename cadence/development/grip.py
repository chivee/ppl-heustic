"""Repeat only old decisions where tentative low grip prevented acceleration."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from blind.challenge import Case
from causes.contest import disturbance
from direct.score import insist
from plateau.contest import run_candidate

ROOT = Path(__file__).resolve().parents[2]


def jobs():
    for name in ("plateau", "crosscheck"):
        with (ROOT / name / "results/search.jsonl").open() as f:
            for i, r in enumerate(map(json.loads, f), 1):
                w = r["rows"]["walker"]
                if (
                    w["choice"] == "hold"
                    and not w["projected"]
                    and w["contact"][1] > 0.35
                    and not w.get("fit")
                ):
                    yield name, i, Case(**r["case"]), r["rows"]


def run(job):
    name, i, c, rows = job
    alt = run_candidate(c.seed, disturbance(c), "no_grip")
    prev = rows["walker"]
    insist(alt["contact"] == prev["contact"], "different path")
    if alt["choice"] != "faster":
        insist(alt["score"] == prev["score"], "unexpected change")
        return
    return {
        "study": name,
        "line": i,
        "family": c.family,
        "posterior": prev["contact"][1],
        "old": prev["score"],
        "alternative": alt["score"],
        "median5": rows["median5"]["score"],
        "steps": [prev["steps"], alt["steps"]],
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for row in pool.map(run, jobs()):
            if row:
                print(json.dumps(row, allow_nan=False), flush=True)
