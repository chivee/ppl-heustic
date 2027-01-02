"""Paired load interventions with a common prefix for all decision rules."""

import copy
import json
import secrets
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from cadence.contest import check as previous
from direct.score import insist

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
N = 64
STRATA = ("level", "slip", "grip", "bias")
ARMS = ("safe", "fast", "pooled", "cadence")
STEP = 406


def cases(key):
    for panel in range(2):
        rng = np.random.default_rng([key, 812, panel])
        seeds = rng.choice(500_000_000, N * len(STRATA), replace=False)
        for i, seed in enumerate(seeds):
            ground = STRATA[i // N]
            onset = int(rng.integers(120, 320) if not panel else rng.integers(245, 346))
            delta = rng.uniform(0.12, 0.32)
            friction = {
                "level": 1.0,
                "slip": 1.0 - delta,
                "grip": 1.0 + delta,
                "bias": 1.0 + delta * rng.choice([-1, 1]),
            }[ground]
            sigma = rng.uniform(0.0005, 0.0065) if not panel else rng.uniform(0.002, 0.0075)
            start = onset + int(rng.integers(-75, 75))
            shift = rng.uniform(-1, 1) if ground == "bias" else 0.0
            light = rng.uniform(0.82, 0.92) if not panel else rng.uniform(0.81, 0.93)
            for mass in (1.0, light):
                yield {
                    "panel": panel,
                    "group": ground,
                    "seed": 17_000_000_000 + 500_000_000 * panel + int(seed),
                    "mass": mass,
                    "friction": float(friction),
                    "onset": onset,
                    "sigma": sigma,
                    "start": start,
                    "shift": shift,
                }


def tape(c):
    noise = np.random.default_rng([c["seed"], 821]).normal(size=(1000, 17)) * c["sigma"]
    noise[c["start"] : c["start"] + 160, :2] += np.array([0.06, -0.085]) * c["shift"]
    switch = {"onset": c["onset"], "mass_scale": c["mass"], "friction_scale": c["friction"]}
    return noise, np.zeros(1000, dtype=bool), {}, switch


def episode(agent, seed, dist, branch=False):
    import mujoco

    from causes.world import change, make_env, stack_perturbations

    noise, delay, phys, switch = dist
    env = stack_perturbations(make_env("Walker2d-v5"), phys, rng_seed=seed)
    try:
        obs, _ = env.reset(seed=seed)
        act = agent.start()
        a = act.__self__
        last = np.zeros(6)
        total = 0.0
        for t in range(1000):
            if switch and t == switch["onset"]:
                change(env, switch)
            u = act(obs + noise[t], t)
            obs, r, done, tr, _ = env.step(last if delay[t] else u)
            last = u
            total += float(r)
            if done or tr or (branch and t + 1 == STEP and a.selected is not None):
                break
        record = {"score": total, "steps": t + 1}
        if not branch:
            return dict(
                **record,
                selected=getattr(a, "selected", None),
                estimates=getattr(a, "estimates", None),
            )
        scores = {arm: record for arm in ARMS}
        if a.selected is not None and not (done or tr):
            # The physics has already switched. Only the time limit and
            # MuJoCo data mutate on the remaining deterministic steps.
            insist(t + 1 == STEP and switch["onset"] < STEP and not delay.any(), "unexpected tape")
            raw = env.unwrapped
            state = copy.copy(raw.data)
            for arm in ARMS:
                env.env._elapsed_steps = STEP
                mujoco.mj_copyData(raw.data, raw.model, state)
                actor = copy.deepcopy(act)
                actor.__self__.install(arm)
                y = obs.copy()
                score = total
                for j in range(STEP, 1000):
                    y, r, done, tr, _ = env.step(actor(y + noise[j], j))
                    score += float(r)
                    if done or tr:
                        break
                scores[arm] = {"score": score, "steps": j + 1}
        return {
            "estimates": a.estimates,
            "selected": a.selected,
            "reading": a.reading,
            "short": float(a.mass.mean),
            "load": float(a.load),
            "prefix": record,
            "scores": scores,
        }
    finally:
        env.close()


def trial(c):
    from drive.policy import Drive

    class Deferred(Drive):
        def apply(self, choice):
            pass

        def install(self, arm):
            if arm != "cadence":
                super().apply(arm)

    return dict(case=c, **episode(Deferred(), c["seed"], tape(c), True))


def check():
    previous()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, name = line.split()
        insist(sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest, name)


def keyfile(path):
    token = path.read_text().strip()
    insist(sha256(token.encode()).hexdigest() == (ROOT / "seed.sha256").read_text().strip(), "key")
    return int(token, 16)


def run(path, out):
    check()
    jobs = list(cases(keyfile(path)))
    out.mkdir(mode=0o700, exist_ok=False)
    with ProcessPoolExecutor(4) as pool, (out / "branches.jsonl").open("x") as f:
        for i, row in enumerate(pool.map(trial, jobs), 1):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
            if i % 32 == 0:
                print(i, len(jobs), flush=True)
    check()
    (out / "seed.txt").write_bytes(path.read_bytes())
    print("revealed")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if len(sys.argv) == 2:
        token = secrets.token_hex(16)
        with path.open("x") as f:
            f.write(token + "\n")
        print(sha256(token.encode()).hexdigest())
    else:
        run(path, Path(sys.argv[2]))
