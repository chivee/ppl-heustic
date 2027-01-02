"""Matched alternative decisions on the original median-attack paths. No new attack."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from balance.contest import RESULTS, run_candidate
from balance.score import verify
from causes.contest import FAMILIES, LANES, disturbance
from direct.score import insist
from inertia.score import outcome

ACTIONS = ("stay", "shorter", "faster")
RULES = ("observed", *ACTIONS, "pitch_only", "true_grip", "best_action", "best_with_median")


def subset(log, paths):
    selected = {c for path in paths["median5"] for c in path}
    return [
        (n, c, row["walker"])
        for n, (c, row) in enumerate(log.items(), 1)
        if c in selected and row["walker"]["choice"] != "stay"
    ]


def pair(task):
    from balance import policy
    from sole.policy import Adjustment

    line, c, record = task
    other = "shorter" if record["choice"] == "faster" else "faster"
    tape = disturbance(c)
    states = []

    class Replay(policy.Balance):
        def adjust(self):
            super().adjust()
            states.append([self.pitch, self.choice])
            # Re-use the exact unmodified plant and change only the action rule.
            insist(self.choice == record["choice"], "pre-decision mismatch")
            if self.force == "stay":
                self.engine.plant = self.engine.plant.plant
            else:
                self.engine.plant = Adjustment(self.engine.plant.plant, self.force == "shorter")
            self.choice = self.force

    options = {}
    with patch.object(policy, "Balance", Replay):
        for mode in ("stay", other):
            Replay.force = mode
            row = run_candidate(c.seed, tape)
            insist(
                row["contact"] == record["contact"] and row["choice"] == mode,
                "different information",
            )
            insist(
                row["trip"] == record["trip"] and row["events"] == record["events"],
                "different history",
            )
            options[mode] = {k: row[k] for k in ("steps", "score")}
    insist(len(states) == 2 and states[0] == states[1], "different tilt")
    return {"line": line, "pitch": states[0][0], "alternatives": options}


def scores(c, w, entry, extra):
    choice = w["choice"]
    actual = {k: w[k] for k in ("steps", "score")}
    options = entry["alternatives"] | {choice: actual}
    insist(set(options) == set(ACTIONS) and len(entry["alternatives"]) == 2, "coverage")
    for row in options.values():
        outcome(row)
    tilt = abs(entry["pitch"]) > 0.025
    low = w["contact"][1] > 0.35
    insist(choice == ("shorter" if low or tilt else "faster"), "choice")
    _, _, initial, switch = disturbance(c)
    true = (switch if switch and switch["onset"] <= 405 else initial).get("friction_scale", 1.0)
    no_grip = "shorter" if tilt else "faster"
    if c.trial == 0:
        for action, arm in (("stay", "unchanged"), (no_grip, "no_grip")):
            r = extra[c][arm]
            insist(options[action] == {k: r[k] for k in actual}, "different ablation outcome")
    perfect = "shorter" if tilt or true < 1.0 else "faster"
    out = [options[a]["score"] for a in (choice, *ACTIONS, no_grip, perfect)]
    return [*out, max(out)], (true < 1.0, low, tilt)


def interval(values):
    # One value per independent initial condition, always keeping the family count.
    x = values.reshape((len(FAMILIES), LANES, -1))
    rng = np.random.default_rng(7219)
    m = np.zeros((20000, x.shape[-1]))
    for g in x:
        m += g[rng.integers(0, LANES, (len(m), LANES))].mean(1) / len(x)
    lo, hi = np.quantile(m, [0.025, 0.975], axis=0)
    return {
        rule: {"mean": float(v), "lo": float(l), "hi": float(h)}
        for rule, v, l, h in zip(RULES, values.mean(0), lo, hi, strict=True)
    }


def analyze(log, paths, best, extra, entries):
    actions = {}
    flags = []
    for (line, c, w), entry in zip(subset(log, paths), entries, strict=True):
        insist(entry["line"] == line, "order")
        vals, f = scores(c, w, entry, extra)
        actions[c] = vals
        flags.append(f)

    def differences(c):
        a = log[c]["walker"]["score"]
        med = log[c]["median5"]["score"]
        values = actions.get(c, [a] * 7)
        return np.array([*values, max(values[-1], med)]) - med

    track = paths["median5"]
    d = np.array([[differences(c) for c in path] for path in track])
    selected = np.array([differences(c) for c in best["median5"]])
    worst = d.min(1)
    insist(np.array_equal(selected[:, 0], worst[:, 0]), "different worst point")
    first = d[:, :4].mean(1)
    choose = np.array(list(actions.values()))
    f = np.asarray(flags, dtype=bool)
    return {
        "paths": len(track),
        "points": len(track) * 8,
        "decisions": len(actions),
        "extra_episodes": len(actions) * 2,
        "first_four_decisions": sum(c.trial < 4 for c in actions),
        "grip_changed_decision": int(sum(f[:, 1] & ~f[:, 2])),
        "low_grip": int(sum(f[:, 0])),
        "correct_low": int(sum(f[:, 0] & f[:, 1])),
        "false_low": int(sum(~f[:, 0] & f[:, 1])),
        "first_minus_median": interval(first),
        "fixed_picks_minus_median": interval(selected),
        "worst_minus_median": interval(worst),
        "first_minus_observed": interval(first - first[:, :1]),
        "worst_minus_observed": interval(worst - worst[:, :1]),
        "decision_subset": dict(zip(RULES[:-1], choose.mean(0), strict=True)),
        "unchanged_paths": int(sum(np.all(d[:, :, 0] == d[:, :, 6], axis=1))),
        "positive_oracle_paths": int(sum(worst[:, 6] > 0)),
        "negative_oracle_paths": int(sum(worst[:, 6] < 0)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    args = p.parse_args()
    data = verify()
    if args.simulate:
        with ProcessPoolExecutor(4) as pool:
            for r in pool.map(pair, subset(*data[:2])):
                print(json.dumps(r, separators=(",", ":"), allow_nan=False), flush=True)
    else:
        with (RESULTS / "alternatives.jsonl").open() as f:
            print(json.dumps(analyze(*data, map(json.loads, f)), indent=2, allow_nan=False))
