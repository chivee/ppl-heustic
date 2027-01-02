"""Paired causal follow-up with an observer on the fixed causes.Walker stream."""

import argparse
import json
import secrets
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from causes.run import locked as earlier_lock

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
GROUPS = ("stable", "unload", "heavier", "surface", "bias", "combined")
N = 48
METHODS = ("walker", "impact", "always", "raw", "threshold", "median5")
TIMES = (100, 250, 400)


def design(key):
    rng = np.random.default_rng([key, 1756])
    seeds = rng.choice(500_000_000, N * len(GROUPS), replace=False)
    for i, s in enumerate(seeds):
        group = GROUPS[i // N]
        onset = int(rng.integers(120, 320))
        mass = 1.0
        if group in ("unload", "heavier", "combined"):
            mass += (1.0 if group == "heavier" else -1.0) * rng.uniform(0.08, 0.18)
        friction = 1.0
        if group in ("surface", "combined"):
            friction += (1.0 if i % 2 else -1.0) * rng.uniform(0.12, 0.32)
        bias = rng.uniform(-1.0, 1.0) if group in ("bias", "combined") else 0.0
        yield {
            "seed": 8_000_000_000 + int(s),
            "family": group,
            "onset": onset,
            "mass_scale": mass,
            "friction_scale": friction,
            "bias": bias,
            "start": onset + int(rng.integers(-75, 76)),
            "sigma": rng.uniform(0.0005, 0.0065),
        }


def tape(spec):
    noise = np.random.default_rng([spec["seed"], 90]).normal(size=(1000, 17)) * spec["sigma"]
    start = spec["start"]
    noise[start : start + 160, :2] += np.array([0.06, -0.085]) * spec["bias"]
    return noise


def play(spec, noise, method):
    from blind.sim import make_env, stack_perturbations
    from causes.world import change, controller
    from pressure.model import Always, Impact, Release

    env = stack_perturbations(make_env("Walker2d-v5"), {}, rng_seed=spec["seed"])
    try:
        if method in ("impact", "always"):
            act = (Release() if method == "impact" else Always()).start()
        else:
            act = controller(method)
        obs, _ = env.reset(seed=spec["seed"])
        observer = Impact()
        snapshots = {}
        score = 0.0
        for t in range(1000):
            if t == spec["onset"] and (spec["mass_scale"] != 1.0 or spec["friction_scale"] != 1.0):
                change(env, spec)
            sensors = obs + noise[t]
            u = act(sensors, t)
            if method == "walker":
                observer.update(sensors, t)
                rel = t - spec["onset"]
                if rel in TIMES:
                    snapshots[str(rel)] = [act.__self__.grip.running, observer.mean]
            obs, r, done, tr, _ = env.step(u)
            score += float(r)
            if done or tr:
                break
        result = {"score": score, "steps": t + 1}
        if method == "walker":
            snapshots["last"] = [act.__self__.grip.running, observer.mean]
            result["estimates"] = snapshots
        if method in ("impact", "always"):
            result["applied"] = act.__self__.applied
        return result
    finally:
        env.close()


def trial(spec):
    noise = tape(spec)
    return {"spec": spec, "rows": {m: play(spec, noise, m) for m in METHODS}}


def check():
    earlier_lock()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)


def read_key(path):
    token = path.read_text().strip()
    if sha256(token.encode()).hexdigest() != (ROOT / "seed.sha256").read_text().strip():
        raise ValueError("unregistered key")
    return int(token, 16)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", type=Path)
    p.add_argument("dest", type=Path, nargs="?")
    args = p.parse_args()
    if args.dest is None:
        token = secrets.token_hex(16)
        with args.key.open("x") as f:
            args.key.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        check()
        key = read_key(args.key)
        args.dest.mkdir(mode=0o700, exist_ok=False)
        records = []
        with ProcessPoolExecutor(4) as pool:
            for r in pool.map(trial, design(key)):
                records.append(r)
                if len(records) % 24 == 0:
                    print(len(records), flush=True)
        check()
        with (args.dest / "trials.jsonl").open("x") as out:
            for row in records:
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)
        (args.dest / "seed.txt").write_text(args.key.read_text())
