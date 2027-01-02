"""Post-reveal comparisons on the original selections. Not a fresh attack."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from causes.score import broken
from direct.score import insist
from rescue.contest import RESULTS, disturbance, run_candidate
from rescue.score import audit, verify

ARMS = ("no_mass", "no_pulse")


def evaluate(c):
    tape = disturbance(c)
    return {m: run_candidate(c.seed, tape, m) for m in ARMS}


def points(log, best):
    targeted = set(best["median5"])
    failures = {c for group in best.values() for c in group if broken(log[c])}
    return {i: c for i, c in enumerate(log, 1) if c in targeted or c in failures}


def abstention(log, paths):
    # On an already observed set of actions, choose the better entire
    # trajectory with hindsight. This does not rerun adaptive search.
    out = {}
    for n in (1, 2, 4, 8):
        delta = np.array(
            [
                [log[c]["walker"]["score"] - log[c]["median5"]["score"] for c in path[:n]]
                for path in paths["median5"]
            ]
        )
        worst = delta.min(1)
        out[str(n)] = {
            "any_tie": int((delta == 0).any(1).sum()),
            "all_wins": int((worst > 0).sum()),
            "any_loss": int((worst < 0).sum()),
            "hindsight": np.maximum(worst, 0).mean(),
        }
    return out


def summarize(log, paths, best, extra, rows):
    targets = set(best["median5"])
    selected = []
    failures = {}
    for (i, c), r in zip(points(log, best).items(), rows, strict=True):
        insist(i == r["line"] and r["seed"] == c.seed, "wrong point")
        arms = r["arms"]
        insist(set(arms) == set(ARMS), "unknown arm")
        for m, arm in arms.items():
            audit(m, arm, log[c])
            if c in extra:
                insist(extra[c][m] == arm, "initial ablation")
        all_rows = log[c] | arms
        if c in targets:
            selected.append(all_rows)
        if broken(log[c]):
            failures[str(i)] = {m: v["steps"] for m, v in all_rows.items()}
    out = {}
    for m in ("walker", *ARMS):
        d = np.array([r[m]["score"] - r["median5"]["score"] for r in selected])
        out[m] = {
            "mean": np.mean([r[m]["score"] for r in selected]),
            "gap": d.mean(),
            "wins": int((d > 0).sum()),
            "ties": int((d == 0).sum()),
            "losses": int((d < 0).sum()),
            "full": sum(r[m]["steps"] == 1000 for r in selected),
        }
    return {"median_target": out, "failure_steps": failures, "abstention": abstention(log, paths)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    args = p.parse_args()
    log, paths, best, extra = verify()
    if args.simulate:
        chosen = points(log, best)
        with ProcessPoolExecutor(2) as pool:
            for (i, c), arms in zip(
                chosen.items(), pool.map(evaluate, chosen.values()), strict=True
            ):
                print(
                    json.dumps(
                        {"line": i, "seed": c.seed, "arms": arms},
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                )
    else:
        with (RESULTS / "posthoc.jsonl").open() as f:
            print(
                json.dumps(
                    summarize(log, paths, best, extra, map(json.loads, f)),
                    indent=2,
                    allow_nan=False,
                )
            )
