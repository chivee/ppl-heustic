"""A separate, same-seed adversary that only maximizes median5's lead."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from blind.challenge import Case
from causes.contest import EXTRA, disturbance
from inertia.run import save
from pressure.study import check as earlier_check

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
N = 24
METHODS = ("raw", "threshold", "median5", "walker", "smooth")
FAMILIES = EXTRA


def search(key, evaluate):
    rng = np.random.default_rng([key, 3021])
    seeds = rng.choice(500_000_000, N * len(FAMILIES), replace=False)
    bases = [
        Case("carry", FAMILIES[i // N], "median5", i % N, -1, int(seed) + 8_500_000_000, ())
        for i, seed in enumerate(seeds)
    ]
    log = {}
    picks = [None] * len(bases)
    for start, budget, radius in [(0, 4, 0.0), (4, 2, 0.24), (6, 2, 0.12)]:
        jobs = []
        for i, base in enumerate(bases):
            for j in range(budget):
                if start:
                    point = np.asarray(picks[i].point) + rng.normal(0.0, radius, 6)
                    point = 1.0 - abs(point % 2.0 - 1.0)
                else:
                    point = rng.random(6)
                jobs.append(replace(base, trial=start + j, point=tuple(point)))

        def gap(c):
            return log[c]["median5"]["score"] - log[c]["smooth"]["score"]

        for j, (c, rows) in enumerate(zip(jobs, evaluate(jobs), strict=True)):
            log[c] = rows
            i = j // budget
            if picks[i] is None or gap(c) > gap(picks[i]):
                picks[i] = c
    return log, picks


def trial(case):
    from carry.policy import Smooth
    from causes.world import change, make_env, simulate, stack_perturbations

    tape = disturbance(case)
    rows = {m: simulate(m, case.seed, tape) for m in METHODS[:-1]}
    noise, delay, physics, spec = tape
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=case.seed)
    try:
        obs, _ = env.reset(seed=case.seed)
        act = Smooth().start()
        total = 0.0
        last = np.zeros(6)
        light, free = 0, 0
        for t in range(1000):
            if t == spec["onset"]:
                change(env, spec)
            u = act(obs + noise[t], t)
            light += int(act.__self__.underload)
            free += int(act.__self__.free)
            obs, r, done, tr, _ = env.step(last if delay[t] else u)
            last = u
            total += float(r)
            if done or tr:
                break
        rows["smooth"] = {"score": total, "steps": t + 1, "light": light, "free": free}
    finally:
        env.close()
    return rows


def check():
    earlier_check()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)


def read_key(path):
    token = path.read_text().strip()
    if sha256(token.encode()).hexdigest() != (ROOT / "seed.sha256").read_text().strip():
        raise ValueError("invalid commitment")
    return int(token, 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keyfile", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.output is None:
        token = secrets.token_hex(16)
        with args.keyfile.open("x") as f:
            args.keyfile.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        check()
        k = read_key(args.keyfile)
        args.output.mkdir(mode=0o700, exist_ok=False)
        with ProcessPoolExecutor(4) as pool:

            def evaluate(jobs):
                for i, r in enumerate(pool.map(trial, jobs), 1):
                    if i % 48 == 0:
                        print(i, "of", len(jobs), flush=True)
                    yield r

            log, _ = search(k, evaluate)
        check()
        save(args.output / "search.jsonl", ({"case": asdict(c), "rows": r} for c, r in log.items()))
        (args.output / "seed.txt").write_text(args.keyfile.read_text())
