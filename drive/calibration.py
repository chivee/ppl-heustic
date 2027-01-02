"""Exploratory comparison with thresholds estimated on past data, never the new panels."""

import json

import numpy as np

from direct.score import insist
from drive.contest import ROOT
from drive.mass import posterior
from drive.policy import SENSOR
from drive.score import MODELS, arm, bootstrap, read


def cutoff(data, name):
    # Match the 50/50 prior of the new experiment. A mistaken acceleration
    # costs three times as much as a missed acceleration.
    y = np.array([r["mass"] < 0.96 for r in data])
    p = np.array([r["probability"][name] for r in data])
    pts = np.unique(np.clip(p, 0, 1))
    candidates = np.r_[0.0, (pts[:-1] + pts[1:]) / 2, 1.0]
    take = p[:, None] > candidates
    fp = take[~y].sum(0)
    fn = (~take[y]).sum(0)
    cost = 3 * fp * y.sum() + fn * (~y).sum()
    # Resolve ties in favour of the higher threshold.
    ix = int(np.flatnonzero(cost == cost.min())[-1])
    return {"cut": float(candidates[ix]), "false": int(fp[ix]), "missed": int(fn[ix])}


def equivalent():
    # All non-nominal grid points lie below nominal. Each likelihood
    # ratio against nominal is strictly decreasing in the reading.
    lo, hi = 0.80, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if posterior(mid, SENSOR["sigma"])[1] > 0.75:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def analyze(rows, dev):
    insist(len(dev) == 558, "development histories")
    learned = {name: cutoff(dev, name) for name in MODELS}
    x = equivalent()
    eligible = np.array([r["estimates"] is not None for r in rows])
    fast = np.array([r["scores"]["fast"]["score"] for r in rows])
    safe = np.array([r["scores"]["safe"]["score"] for r in rows])
    selected = np.array([arm(r, "recent") == "fast" for r in rows])
    ref = np.where(selected, fast, safe)
    scalar = np.array([r["reading"] is not None and r["reading"] < x for r in rows])
    insist((selected == scalar).all(), "threshold mismatch")
    result = {
        "equivalent_cut": x,
        "equivalent_matches": int((selected == scalar).sum()),
        "retuned": learned,
    }
    gaps = []
    for name, stats in learned.items():
        take = np.array(
            [r["estimates"] is not None and r["estimates"][name][1] > stats["cut"] for r in rows]
        )
        score = np.where(take, fast, safe)
        delta = ref - score
        stats["mean"] = float(score.mean())
        stats["gap"] = float(delta.mean())
        stats["per_panel"] = delta.reshape(2, -1).mean(1).tolist()
        stats["changed_vs_recent"] = int((take != selected).sum())
        stats["recovered_vs_original"] = float(
            score.mean() - np.mean([r["scores"][arm(r, name)]["score"] for r in rows])
        )
        gaps.append(delta)
    # The bootstrap helper reserves its first two columns for errors.
    z = np.zeros((len(rows), 2))
    b = bootstrap(np.c_[z, np.array(gaps).T], eligible)
    for j, stats in enumerate(learned.values()):
        stats["paired95"] = np.quantile(b[:, j + 2], [0.025, 0.975]).tolist()
    return result


if __name__ == "__main__":
    dev = list(map(json.loads, (ROOT / "development/probabilities.jsonl").read_text().splitlines()))
    print(json.dumps(analyze(read(), dev), allow_nan=False, indent=2))
