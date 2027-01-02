"""Cache trajectories for designing the recovery reflex. Development only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from blind.challenge import Case
from causes.contest import disturbance
from causes.world import change, make_env, stack_perturbations
from estimator.controls import Point

ROOT = Path(__file__).resolve().parents[2]


def cases():
    for line in (ROOT / "estimator/results/development.jsonl").read_text().splitlines():
        r = json.loads(line)
        yield Case(**r["spec"]), r["rows"]["median5"]
    for folder in ("causes", "carry", "joint", "reset"):
        for line in (ROOT / folder / "results/search.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["case"]["trial"] == 0:
                yield Case(**r["case"]), r["rows"]["median5"]


def training():
    # Prior comparison of the two estimators and a delay study. They
    # precede causes, carry, joint and reset. Exclude dynamic switches.
    for name in ("evidence/results/trials.jsonl", "estimator/results/paired.jsonl"):
        for row in map(json.loads, (ROOT / name).read_text().splitlines()):
            s = row["spec"]
            if "onset" in s:
                continue
            c = Case("train", s["family"], "none", s["lane"], 0, s["seed"], tuple(s["point"]))
            yield c, row["rows"]["median5"]
    for row in map(json.loads, (ROOT / "inertia/results/search.jsonl").read_text().splitlines()):
        c = Case(**row["case"])
        if c.trial == 0 and c.family not in ("traction", "lag_bias", "drift_lag"):
            yield c, None


def capture(pair):
    case, reference = pair
    noise, delay, physics, switch = disturbance(case)
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=case.seed)
    try:
        obs, _ = env.reset(seed=case.seed)
        act = Point(5).start()
        a = act.__self__
        last = np.zeros(6)
        history = np.empty((1000, 30))
        total = 0.0
        for t in range(1000):
            if switch and t == switch["onset"]:
                change(env, switch)
            o = obs + noise[t]
            u = act(o, t)
            h = history[t]
            h[:2] = obs[:2]
            h[2:4] = a.position[:2] - [0, a.pitch_offset]
            h[4:7] = o[8:11]
            h[7:10] = a.mass.mean, a.noise, a.active
            h[10:16] = a.position[2:]
            h[16:22] = u
            h[22:24] = o[:2]
            h[24:30] = o[11:]
            obs, r, done, tr, _ = env.step(last if delay[t] else u)
            total += float(r)
            last = u
            if done or tr:
                break
        if reference and (total != reference["score"] or t + 1 != reference["steps"]):
            raise ValueError(case)
        return history[: t + 1]
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--train", action="store_true")
    args = p.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    data = list(training() if args.train else cases())
    label = "train" if args.train else "check"
    with ProcessPoolExecutor(4) as pool:
        for i in range(0, len(data), 48):
            batch = list(pool.map(capture, data[i : i + 48]))
            np.savez(args.dir / f"{label}-{i:03d}.npz", *batch)
            print(i + len(batch), len(data), flush=True)
