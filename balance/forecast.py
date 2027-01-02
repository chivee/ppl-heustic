"""Post-reveal validation of the simulator used for developing the corrective actions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from balance.score import RESULTS, verify
from causes.contest import disturbance
from direct.score import insist


def tasks(log, best):
    chosen = set(best["median5"])
    for i, (c, r) in enumerate(log.items(), 1):
        if r["walker"]["events"] and (c.trial < 4 or c in chosen):
            yield i, c, r, c in chosen


def simulate(task):
    from balance.development.search import setup
    from balance.policy import Balance
    from causes.world import change, make_env, stack_perturbations
    from estimator.controls import Point

    i, c, rows, _picked = task
    t, k, q = rows["walker"]["events"][0]
    insist(rows["walker"]["trip"] < 0, "mixed intervention")
    n = min(180 if k >= 14 else 100, 1000 - t)
    noise, delay, initial, event = disturbance(c)
    outcomes = []
    for m, actor in [("median5", Point(5)), ("walker", Balance())]:
        env = stack_perturbations(make_env("Walker2d-v5"), initial, rng_seed=c.seed)
        phys = initial
        act = actor.start()
        a = act.__self__
        try:
            obs, _ = env.reset(seed=c.seed)
            last = np.zeros(6)
            total = partial = 0.0
            for j in range(1000):
                if event and j == event["onset"]:
                    change(env, event)
                    phys = event
                o = obs + noise[j]
                u = act(o, j)
                if j == t:
                    d = env.unwrapped.data
                    state = np.r_[d.qpos, d.qvel, last, total]
                    if m == "median5":
                        before = state
                        sample = np.r_[
                            obs[:2],
                            a.position[:2] - [0, a.pitch_offset],
                            o[8:11],
                            a.mass.mean,
                            a.noise,
                            a.active,
                            a.position[2:],
                            u,
                            o[:2],
                            o[11:],
                        ]
                        seed = np.r_[
                            phys.get("friction_scale", 1.0),
                            phys.get("mass_scale", 1.0),
                            state[:18],
                            i,
                            rows[m]["steps"],
                            t,
                            last,
                            sample,
                            np.c_[noise[t : t + n], delay[t : t + n]].ravel(),
                        ]
                    else:
                        np.testing.assert_array_equal(before, state)
                        insist(a.guard.events == [(t, k, q)], "different trigger")
                obs, reward, done, tr, _ = env.step(last if delay[j] else u)
                if t <= j < t + n:
                    partial += float(reward)
                total += float(reward)
                last = u
                if done or tr:
                    break
            insist(rows[m]["steps"] == j + 1 and rows[m]["score"] == total, "replay mismatch")
            outcomes.append([partial, min(n, j + 1 - t)])
        finally:
            env.close()
    return setup(seed), n, k, outcomes


def paired(jobs):
    from balance.development.search import ROOT, core
    from balance.safety import PROGRAM

    with ProcessPoolExecutor(2) as pool:
        cached = list(pool.map(simulate, jobs))
    with patch.object(core, "ROOT", ROOT):
        ev = core.build()
    for (i, _, _, _), (seed, n, k, actual) in zip(jobs, cached, strict=True):
        insist(len(seed) == 98 + n * 18, "tape shape")
        p = np.c_[np.stack([np.zeros(24), PROGRAM[k]]), [n, n]]
        approx = ev([seed], p)[:, 0, :]
        yield {"line": i, "predicted": approx.tolist(), "executed": actual}


def contrast(p):
    (x, n), (y, m) = p
    return np.array([y - x, m - n, m - n + 0.045 * (y - x)])


def describe(a):
    forecast = a[:, 2]
    actual = a[:, 5]
    overall = a[:, 6]
    return {
        "n": len(a),
        "means": dict(
            zip(
                (
                    "predicted_reward",
                    "predicted_steps",
                    "predicted_utility",
                    "executed_reward",
                    "executed_steps",
                    "executed_utility",
                    "episode_reward",
                ),
                a.mean(0),
                strict=True,
            )
        ),
        "return_split": {
            k: {
                "n": int(mask.sum()),
                "net": float(overall[mask].sum()),
                "wins": int((overall[mask] > 0).sum()),
            }
            for k, mask in [("predicted_gain", forecast > 0), ("no_predicted_gain", forecast <= 0)]
        },
        "utility_mae": float(np.mean(abs(forecast - actual))),
        "r_utility": float(np.corrcoef(forecast, actual)[0, 1]),
        "r_return": float(np.corrcoef(forecast, overall)[0, 1]),
        "positive_prediction": int(sum(forecast > 0)),
        "positive_then_short_gain": int(sum((forecast > 0) & (actual > 0))),
        "positive_then_full_gain": int(sum((forecast > 0) & (overall > 0))),
        "positive_then_large_loss": int(sum((forecast > 0) & (overall < -1000))),
        "short_gain_full_loss": int(sum((actual > 0) & (overall < 0))),
        "short_loss_full_gain": int(sum((actual < 0) & (overall > 0))),
    }


def evaluate(jobs, rows):
    samples = []
    for (i, c, r, picked), item in zip(jobs, rows, strict=True):
        w = r["walker"]
        t, k, _ = w["events"][0]
        n = min(180 if k >= 14 else 100, 1000 - t)
        insist(i == item["line"], "wrong point")
        for j, name in enumerate(("median5", "walker")):
            insist(item["executed"][j][1] == min(n, r[name]["steps"] - t), "wrong horizon")
        gain = w["score"] - r["median5"]["score"]
        samples.append(
            np.r_[
                contrast(item["predicted"]),
                contrast(item["executed"]),
                gain,
                c.trial < 4,
                picked,
                k >= 14,
            ]
        )
    a = np.stack(samples)
    return {
        key: {
            label: describe(a[subset & cond, :7])
            for label, cond in [
                ("all", np.ones(len(a), dtype=bool)),
                ("near", a[:, 9] == 0),
                ("early", a[:, 9] == 1),
            ]
        }
        for key, subset in [("first_four", a[:, 7] == 1), ("median5", a[:, 8] == 1)]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    log, _, best, _ = verify()
    jobs = list(tasks(log, best))
    if p.parse_args().simulate:
        for r in paired(jobs):
            print(json.dumps(r, separators=(",", ":"), allow_nan=False))
    else:
        with (RESULTS / "forecasts.jsonl").open() as f:
            print(json.dumps(evaluate(jobs, map(json.loads, f)), indent=2, allow_nan=False))
