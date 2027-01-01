"""Fresh paired diagnostic, separate from the frozen multi-objective tournament."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import secrets

import numpy as np
from blind.challenge import Case

ROOT = Path(__file__).resolve().parent
FAMILIES = ("traction", "drift_lag", "lag_bias", "switch_clean", "switch_noise")
METHODS = ("adaptive", "median5", "median15", "hold", "reference")
N = 96
CHECKPOINTS = (10, 50, 100, 200)


def conditions(key):
    rng = np.random.default_rng([key, 85])
    seeds = rng.choice(500_000_000, N * len(FAMILIES), replace=False)
    for i, family in enumerate(FAMILIES):
        for j in range(N):
            seed = int(seeds[i * N + j]) + 6_500_000_000
            spec = dict(family=family, seed=seed, lane=j)
            if family.startswith("switch"):
                spec.update(
                    onset=int(rng.integers(140, 301)),
                    sigma=0.003 if family == "switch_noise" else 0.0,
                    mass=1.0 + (1.0 if j % 2 else -1.0) * rng.uniform(0.08, 0.18),
                )
            else:
                spec.update(point=rng.random(6).tolist())
            yield spec


def setup(spec):
    from direct.attack import tape

    if "point" in spec:
        c = Case(
            "mass", spec["family"], "none", spec["lane"], 0, spec["seed"], tuple(spec["point"])
        )
        return tape(c)
    noise = np.random.default_rng([spec["seed"], 29]).normal(size=(1000, 17)) * spec["sigma"]
    return noise, np.zeros(1000, dtype=bool), {}


def rollout(spec, disturbance, name):
    from estimator.controls import actor
    from blind.sim import make_env, stack_perturbations

    noise, delay, config = disturbance
    env = stack_perturbations(make_env("Walker2d-v5"), config, rng_seed=spec["seed"])
    try:
        obs, _ = env.reset(seed=spec["seed"])
        act = actor(name).start()
        last, score = np.zeros(6), 0.0
        onset = spec.get("onset", 0)
        common = {}
        for t in range(1000):
            if onset and t == onset:
                import mujoco
                from hl_audit.perturbations import apply_physics_scales

                base = env.unwrapped
                apply_physics_scales(
                    base.model,
                    env._scratch_data,
                    env._snap,
                    friction_scale=1.0,
                    mass_scale=spec["mass"],
                )
                mujoco.mj_forward(base.model, base.data)
            u = act(obs + noise[t], t)
            if name == "reference" and t - onset in CHECKPOINTS:
                mass = act.__self__.mass
                common[str(t - onset)] = dict(
                    adaptive=mass.mean, median5=mass.short.mean, median15=mass.long.mean
                )
            obs, reward, done, timed_out, _ = env.step(last if delay[t] else u)
            last = u
            score += float(reward)
            if done or timed_out:
                break
        row = dict(score=score, steps=t + 1)
        if name == "reference":
            row["measurements"] = common
        return row
    finally:
        env.close()


def run(spec):
    disturbance = setup(spec)
    truth = spec.get("mass", disturbance[2].get("mass_scale", 1.0))
    rows = {m: rollout(spec, disturbance, m) for m in METHODS}
    return dict(spec=spec, mass=truth, rows=rows)


def check():
    for directory in (ROOT.parent / "inertia", ROOT):
        for line in (directory / "frozen.sha256").read_text().splitlines():
            digest, name = line.split()
            if hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest() != digest:
                raise ValueError("unexpected change: " + name)


def read_key(path):
    token = path.read_text().strip()
    if hashlib.sha256(token.encode()).hexdigest() != (ROOT / "seed.sha256").read_text().strip():
        raise ValueError("wrong seed")
    return int(token, 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    check()
    if args.out is None:
        token = secrets.token_hex(16)
        with args.key.open("x") as file:
            args.key.chmod(0o600)
            print(token, file=file)
        print(hashlib.sha256(token.encode()).hexdigest())
    else:
        key = read_key(args.key)
        results = []
        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(run, conditions(key)):
                results.append(row)
                if len(results) % 24 == 0:
                    print("completed", len(results), flush=True)
        check()
        args.out.mkdir(mode=0o700)
        with (args.out / "paired.jsonl").open("x") as f:
            for row in results:
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
        (args.out / "seed.txt").write_text(args.key.read_text())
