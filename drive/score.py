"""Score every policy from its actual closed-loop branch. Resample pairs together."""

import json
import sys

import numpy as np

from direct.score import insist
from drive.contest import ARMS, RESULTS, STEP, STRATA, N, cases, check, keyfile
from drive.policy import SENSOR, choose, posterior

MODELS = ("recent", "impulse", "short", "hybrid")
AUX = ("median5", "switch", "point", "oracle", "hindsight")
PRIMARY = ("mass_error", "brier", "impulse", "safe", "fast", "pooled", "cadence")
REPS = 50000


def validate(r, c):
    insist(r["case"] == c, "wrong case")
    row = r["scores"]
    insist(tuple(row) == ARMS, "arms")
    for v in row.values():
        insist(1 <= v["steps"] <= 1000 and np.isfinite(v["score"]), "invalid outcome")
    est = r["estimates"]
    if est is None:
        insist(
            r["selected"] is None
            and r["reading"] is None
            and all(y == r["prefix"] for y in row.values()),
            "ineligible",
        )
        return
    insist(r["prefix"]["steps"] == STEP and tuple(est) == MODELS, "wrong decision")
    insist(all(0.76 <= m <= 1.24 and 0 <= p <= 1 + 1e-13 for m, p in est.values()), "posterior")
    for name, z, s in [
        ("recent", "reading", "sigma"),
        ("short", "short", "short"),
        ("hybrid", "load", "hybrid"),
    ]:
        insist(tuple(est[name]) == posterior(r[z], SENSOR[s]), "estimate")
    insist(r["selected"] == choose(est["recent"][1]), "choice")


def arm(r, name):
    if name in ARMS:
        return name
    if not r["estimates"]:
        return "cadence"
    if name in MODELS:
        return choose(r["estimates"][name][1])
    if name == "hindsight":
        return max(("safe", "fast"), key=lambda a: r["scores"][a]["score"])
    light = {
        "oracle": r["case"]["mass"] < 0.96,
        "median5": r["short"] < 0.95,
        "switch": r["load"] < 0.95,
        "point": r["reading"] < 0.95,
    }
    return "fast" if light[name] else "safe"


def read():
    check()
    rows = list(map(json.loads, (RESULTS / "branches.jsonl").read_text().splitlines()))
    for r, c in zip(rows, cases(keyfile(RESULTS / "seed.txt")), strict=True):
        validate(r, c)
    return rows


def bootstrap(values, eligible):
    # Cluster both masses for each initial state. Error metrics use only
    # reached decisions, while all trials enter every return contrast.
    rng = np.random.default_rng(235989)
    sums = values.reshape(-1, N, 2, values.shape[1]).sum(axis=2)
    counts = eligible.reshape(-1, N, 2).sum(axis=2)
    out = []
    for _ in range(REPS // 500):
        total = np.zeros((500, values.shape[1]))
        size = np.zeros(500)
        for layer, weights in zip(sums, counts, strict=True):
            w = rng.multinomial(N, np.full(N, 1 / N), size=500)
            total += w @ layer
            size += w @ weights
        total[:, :2] /= size[:, None]
        total[:, 2:] /= len(eligible)
        out.append(total)
    return np.vstack(out)


def describe(rows):
    mass = np.array([r["case"]["mass"] for r in rows])
    light = mass < 0.96
    eligible = np.array([r["estimates"] is not None for r in rows])
    masks = {"normal": ~light, "light": light}
    metrics = {}
    mae = {}
    brier = {}
    for name in MODELS:
        mean, p = np.array([r["estimates"][name] if r["estimates"] else (0, 0) for r in rows]).T
        mae[name] = abs(mass - mean) * eligible
        brier[name] = (light - p) ** 2 * eligible
        metrics[name] = {
            "mae": float(mae[name][eligible].mean()),
            "brier": float(brier[name][eligible].mean()),
        }
    targets = (*MODELS, *ARMS, *AUX)
    decisions = {name: np.array([arm(r, name) for r in rows]) for name in targets}
    scores = {}
    report = {}
    for name in targets:
        acts = decisions[name]
        runs = [r["scores"][a] for r, a in zip(rows, acts, strict=True)]
        scores[name] = s = np.array([r["score"] for r in runs])
        d = scores["recent"] - s
        report[name] = {
            "return": float(s.mean()),
            "gap": float(d.mean()),
            "wins": int((d > 0).sum()),
            "losses": int((d < 0).sum()),
            "full": sum(r["steps"] == 1000 for r in runs),
            "fast": int((acts == "fast").sum()),
            "wrong_light": int((eligible & ~light & (acts == "fast")).sum()),
            "missed_light": int((eligible & light & (acts == "safe")).sum()),
            "by_mass": {g: float(s[m].mean()) for g, m in masks.items()},
        }
    competitors = tuple(k for k in targets if k != "recent")
    columns = ("mass_error", "brier", *competitors)
    values = np.array(
        [
            mae["impulse"] - mae["recent"],
            brier["impulse"] - brier["recent"],
            *(scores["recent"] - scores[name] for name in competitors),
        ]
    ).T
    replicates = bootstrap(values, eligible)
    alpha = 0.025 / len(PRIMARY)
    bands = {}
    for i, name in enumerate(columns):
        sample = values[eligible, i] if i < 2 else values[:, i]
        q = np.quantile(replicates[:, i], [alpha, 0.025, 0.975, 1 - alpha])
        bands[name] = {"mean": float(sample.mean()), "ci95": q[1:3].tolist()}
        if name in PRIMARY:
            bands[name]["joint"] = q[[0, 3]].tolist()
    # Shuffle the decisions within each load pair in expectation, retaining
    # the same take rate. Both potential outcomes are available.
    actual = scores["recent"].copy()
    shuffled = actual.copy()
    for i in range(0, len(rows), 2):
        if eligible[i] and eligible[i + 1]:
            for j in (i, i + 1):
                swap = decisions["recent"][2 * i + 1 - j]
                shuffled[j] = (actual[j] + rows[j]["scores"][swap]["score"]) / 2
    groups = {}
    for group in STRATA:
        sel = np.array([r["case"]["group"] == group for r in rows])
        groups[group] = {k: float((scores["recent"] - scores[k])[sel].mean()) for k in competitors}
    difference = scores["fast"] - scores["safe"]
    return {
        "n": len(rows),
        "eligible": int(eligible.sum()),
        "estimation": metrics,
        "control": report,
        "contrasts": bands,
        "terrain": groups,
        "matched_vs_shuffled": float((actual - shuffled).mean()),
        "fast_minus_safe": {k: float(difference[v].mean()) for k, v in masks.items()},
        "all_positive": all(bands[k]["mean"] > 0 for k in PRIMARY),
        "all_lower_positive": all(bands[k]["joint"][0] > 0 for k in PRIMARY),
    }


def regression():
    insist(
        (RESULTS / "nominal.csv").read_bytes()
        == (RESULTS.parents[1] / "inertia/results/nominal.csv").read_bytes(),
        "nominal",
    )
    rows = list(map(json.loads, (RESULTS / "known.jsonl").read_text().splitlines()))
    prev = RESULTS.parents[1] / "cadence/results"
    cases = list(map(json.loads, (prev / "known.jsonl").read_text().splitlines()))
    for r in map(json.loads, (prev / "failures.jsonl").read_text().splitlines()):
        cases.append({"seed": r["seed"], "family": r["family"], **r["rows"]["walker"]})
    insist(len(rows) == 130, "count")
    diffs = []
    for i, (a, b) in enumerate(zip(rows, cases, strict=True), 1):
        insist((a["seed"], a["family"]) == (b["seed"], b["family"]), "case")
        if i <= 19:
            insist(a["steps"] >= 900 and a["score"] >= 4000, "lost case")
        if a["score"] != b["score"] or a["steps"] != b["steps"]:
            diffs.append([i, b["steps"], a["steps"], a["score"] - b["score"]])
    return {
        "nominal": 256,
        "known": len(rows),
        "changed": diffs,
        "full": sum(r["steps"] == 1000 for r in rows),
    }


def summary(rows):
    a = describe(rows[: len(rows) // 2])
    b = describe(rows[len(rows) // 2 :])
    together = describe(rows)
    return {
        "regression": regression(),
        "A": a,
        "B": b,
        "pooled": together,
        "pass": a["all_positive"] and b["all_positive"] and together["all_lower_positive"],
    }


def failures(rows):
    for j, r in enumerate(rows, 1):
        pick = r["scores"][arm(r, "recent")]
        if pick["steps"] < 1000 or pick["score"] < r["scores"][arm(r, "impulse")]["score"]:
            yield {"line": j, **r}


if __name__ == "__main__":
    rows = read()
    if "--failures" in sys.argv:
        for r in failures(rows):
            print(json.dumps(r, allow_nan=False, separators=(",", ":")))
    else:
        print(json.dumps(summary(rows), indent=2, allow_nan=False))
