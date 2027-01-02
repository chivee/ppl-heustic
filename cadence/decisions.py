"""Post-hoc control comparisons on unchanged points. No reselection, no refit."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cadence.contest import RESULTS
from cadence.score import verify
from causes.contest import FAMILIES, LANES, SIZE, disturbance
from direct.score import insist

SINGLE = {
    "short": "track_mass",
    "no_height": "require_height",
    "no_grip": "use_contact",
    "no_speed": "speed_up",
}
ARMS = (*SINGLE, "simple")


def play(c, tape, arm):
    from cadence.policy import Cadence
    from causes.world import change, make_env, stack_perturbations

    noise, delay, physics, switch = tape
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=c.seed)
    try:
        obs, _ = env.reset(seed=c.seed)
        act = Cadence().start()
        a = act.__self__
        total = 0.0
        previous = np.zeros(6)
        for t in range(1000):
            if switch and t == switch["onset"]:
                change(env, switch)
            if t == 210:
                # Alter the feedback at the first possible phase action.
                if arm == "simple":
                    a.track_mass = False
                    a.use_trim = False
                    a.use_adjustment = False
                else:
                    setattr(a, SINGLE[arm], False)
            u = act(obs + noise[t], t)
            obs, reward, done, tr, _ = env.step(previous if delay[t] else u)
            total += float(reward)
            previous = u
            if done or tr:
                break
        insist(a.trip == 210 and not a.guard.events, "changed switch")
        if arm == "simple":
            insist(
                not a.using_pdf and not a.corrected and not a.projected and a.choice == "stay",
                "unexpected correction",
            )
        return {"score": total, "steps": t + 1, "bins": a.bins.tolist(), "fit": a.fit}
    finally:
        env.close()


def jobs(log, best, extra):
    selected = set(best["median5"])
    for i, (c, r) in enumerate(log.items(), 1):
        if r["walker"]["trip"] < 0:
            continue
        if c in selected or c in extra:
            yield i, c, ARMS if c in selected else ("simple",)


def trial(job):
    i, c, arms = job
    tape = disturbance(c)
    return {"line": i, "alternatives": {arm: play(c, tape, arm) for arm in arms}}


def describe(log, cases, counter):
    diffs = []
    fraction = 0
    for c in cases:
        r = log[c]
        base = r["walker"]
        current = base["score"]
        if base["trip"] < 0:
            diffs.append([0.0] * (len(ARMS) + 1))
            continue
        fraction += 1
        diffs.append(
            [current - counter[c][k]["score"] for k in ARMS] + [current - r["median5"]["score"]]
        )
    insist(len(cases) == 2 * SIZE, "panel size")
    a = np.asarray(diffs)
    blocks = a.reshape(2 * len(FAMILIES), LANES, -1)
    rng = np.random.default_rng(72481)
    out = np.zeros((20000, a.shape[1]))
    for b in blocks:
        out += b[rng.integers(LANES, size=(len(out), LANES))].mean(1) / len(blocks)
    low, high = np.quantile(out, [0.025, 0.975], axis=0)
    return {
        "switched": fraction,
        "n": len(cases),
        "effects": {
            k: {
                "mean": float(x.mean()),
                "conditional": float(x.sum() / fraction),
                "low": low[j],
                "high": high[j],
                "wins": int((x > 0).sum()),
                "losses": int((x < 0).sum()),
                "worst": float(x.min()),
                "by_family": dict(
                    zip(FAMILIES, x.reshape(2, len(FAMILIES), LANES).mean((0, 2)), strict=True)
                ),
            }
            for j, (k, x) in enumerate(zip((*ARMS, "stay_median5"), a.T, strict=True))
        },
    }


def summarize(log, best, extra, records):
    alt = {}
    count = 0
    for (i, c, arms), record in zip(jobs(log, best, extra), records, strict=True):
        insist(
            record["line"] == i and set(record["alternatives"]) == set(arms), "alternative order"
        )
        alt[c] = {**extra.get(c, {})}
        for k, r in record["alternatives"].items():
            insist(
                r["fit"] == log[c]["walker"]["fit"] and r["bins"] == log[c]["walker"]["bins"],
                "different prefix",
            )
            insist(210 < r["steps"] <= 1000 and np.isfinite(r["score"]), "outcome")
            if c in extra and k in SINGLE:
                insist(all(r[m] == extra[c][k][m] for m in r), "different from frozen ablation")
            alt[c][k] = r
            count += 1
    return {
        "simulations": count,
        "points": len(alt),
        "initial": describe(log, list(extra), alt),
        "selected": describe(log, best["median5"], alt),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    log, _, best, extra = verify()
    if p.parse_args().simulate:
        with ProcessPoolExecutor(2) as pool:
            for r in pool.map(trial, jobs(log, best, extra)):
                print(json.dumps(r, separators=(",", ":"), allow_nan=False), flush=True)
    else:
        with (RESULTS / "decisions.jsonl").open() as f:
            print(
                json.dumps(
                    summarize(log, best, extra, map(json.loads, f)), indent=2, allow_nan=False
                )
            )
