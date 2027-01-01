"""Fresh replication of the five diagnostic strata with a new observer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import secrets

import numpy as np

from estimator import study as earlier

ROOT = Path(__file__).resolve().parent
FAMILIES = earlier.FAMILIES
N = earlier.N
METHODS = ("quick", "adaptive", "median5", "reference")
TIMES = (10, 50, 100, 200)


def conditions(key):
    for spec in earlier.conditions(key):
        yield spec | {"seed": spec["seed"] + 500_000_000}


def snapshot(mass):
    return dict(
        quick=mass.quick.mean,
        adaptive=mass.mean,
        median5=mass.median.mean,
        quick_sd=mass.quick.sd,
        adaptive_sd=mass.sd,
    )


def rollout(spec, disturbance, method):
    from blind.sim import make_env, stack_perturbations
    from evidence.model import Reference, Quick

    noise, delays, physics = disturbance
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=spec["seed"])
    try:
        obs, _ = env.reset(seed=spec["seed"])
        act = (Reference() if method == "reference" else Quick()).start()
        last, score = np.zeros(6), 0.0
        onset = spec.get("onset", 0)
        measurements = {}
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
            if method == "reference" and t - onset in TIMES:
                measurements[str(t - onset)] = snapshot(act.__self__.mass)
            obs, reward, done, timeout, _ = env.step(last if delays[t] else u)
            last = u
            score += float(reward)
            if done or timeout:
                break
        if method == "quick":
            return dict(score=score, steps=t + 1)
        measurements["last"] = snapshot(act.__self__.mass)
        return dict(score=score, steps=t + 1, measurements=measurements)
    finally:
        env.close()


def run(spec):
    disturbance = earlier.setup(spec)
    # The two unchanged controls use exactly the previous test harness.
    rows = {m: earlier.rollout(spec, disturbance, m) for m in ("adaptive", "median5")}
    for name in ("reference", "quick"):
        rows[name] = rollout(spec, disturbance, name)
    physics = disturbance[2]
    return dict(spec=spec, mass=spec.get("mass", physics.get("mass_scale", 1.0)), rows=rows)


def verify():
    earlier.check()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, path = line.split()
        if hashlib.sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)


def read(path):
    token = path.read_text().strip()
    if hashlib.sha256(token.encode()).hexdigest() != (ROOT / "seed.sha256").read_text().strip():
        raise ValueError("unexpected key")
    return int(token, 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", type=Path)
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    verify()
    if args.folder is None:
        token = secrets.token_hex(16)
        with args.key.open("x") as f:
            args.key.chmod(0o600)
            print(token, file=f)
        print(hashlib.sha256(token.encode()).hexdigest())
    else:
        rows = []
        with ProcessPoolExecutor(4) as pool:
            for item in pool.map(run, conditions(read(args.key))):
                rows.append(item)
                if len(rows) % 48 == 0:
                    print(len(rows), flush=True)
        verify()
        args.folder.mkdir(mode=0o700)
        with (args.folder / "trials.jsonl").open("x") as f:
            for item in rows:
                print(json.dumps(item, separators=(",", ":"), allow_nan=False), file=f)
        (args.folder / "seed.txt").write_text(args.key.read_text())
