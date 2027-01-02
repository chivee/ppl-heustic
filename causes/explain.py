"""Post-selection diagnostics. These do not rerank or replace any trajectory."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from causes.contest import CONTROLS, EXTRA, FAMILIES, PREVIOUS, TARGETS, disturbance
from causes.score import broken, verify
from direct.score import insist


def decomposition(log, cases, method):
    a, b = [
        np.array([[log[c][m]["score"], log[c][m]["steps"]] for c in cases])
        for m in ("walker", method)
    ]
    u, v = a[:, 0] / a[:, 1], b[:, 0] / b[:, 1]
    duration = (a[:, 1] - b[:, 1]) * (u + v) / 2
    rate = (u - v) * (a[:, 1] + b[:, 1]) / 2
    delta = a[:, 0] - b[:, 0]
    np.testing.assert_allclose(delta, duration + rate, rtol=1e-12, atol=1e-10)
    cells = {}
    for name, mask in {
        "both_full": (a[:, 1] == 1000) & (b[:, 1] == 1000),
        "only_walker_full": (a[:, 1] == 1000) & (b[:, 1] < 1000),
        "only_control_full": (a[:, 1] < 1000) & (b[:, 1] == 1000),
        "neither_full": (a[:, 1] < 1000) & (b[:, 1] < 1000),
    }.items():
        cells[name] = {
            "n": int(mask.sum()),
            "mean": delta[mask].mean() if mask.any() else None,
            "contribution": delta[mask].sum() / len(delta),
        }
    return {
        "n": len(delta),
        "delta": delta.mean(),
        "duration": duration.mean(),
        "rate": rate.mean(),
        "cells": cells,
        "quantiles": np.quantile(delta, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
    }


def breakdown(log, best):
    return {
        t: {
            method: {
                label: decomposition(log, [c for c in best[t] if c.family in group], method)
                for label, group in [
                    ("all", FAMILIES),
                    ("old", PREVIOUS),
                    ("new", EXTRA),
                    *((f, (f,)) for f in FAMILIES),
                ]
            }
            for method in CONTROLS
        }
        for t in TARGETS
    }


def diagnose(c):
    from causes.world import simulate, trial

    noise, delay, physics, switch = disturbance(c)
    rows = trial(c)
    runs = {}
    if np.any(noise):
        runs["clean"] = simulate("walker", c.seed, (np.zeros_like(noise), delay, physics, switch))
    if np.any(delay):
        runs["timely"] = simulate("walker", c.seed, (noise, np.zeros_like(delay), physics, switch))
    for param in ("mass_scale", "friction_scale"):
        if (switch or physics).get(param, 1.0) != 1.0:
            if switch:
                alt = noise, delay, physics, switch | {param: 1.0}
            else:
                alt = noise, delay, physics | {param: 1.0}, switch
            runs[param] = simulate("walker", c.seed, alt)
    for m in ("no_grip", "no_relax", "no_tilt", "no_fast", "release"):
        runs[m] = simulate(m, c.seed, (noise, delay, physics, switch))
    return rows, runs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--witnesses", action="store_true")
    args = p.parse_args()
    log, _, best, _ = verify()
    if args.witnesses:
        picked = {c for v in best.values() for c in v}
        selected = [(i, c) for i, c in enumerate(log, 1) if c in picked and broken(log[c])]
        with ProcessPoolExecutor(4) as pool:
            for (i, c), (rows, diag) in zip(
                selected, pool.map(diagnose, [c for _, c in selected]), strict=True
            ):
                insist(rows == log[c], "replay drift")
                print(
                    json.dumps(
                        {"line": i, "seed": c.seed, "family": c.family, "rows": diag},
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                )
    else:
        print(json.dumps(breakdown(log, best), indent=2, allow_nan=False))
