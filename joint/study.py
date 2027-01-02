"""An independent attack, sharing the three physical distributions with carry."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from carry.study import FAMILIES, N, disturbance
from carry.study import check as check_earlier
from carry.study import search as tournament
from inertia.run import save

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
METHODS = ("raw", "threshold", "median5", "uncorrected", "joint")


def search(key, evaluate):
    # Reuse carry's deterministic 4+2+2 engine. This run has its own key,
    # seed range, controller and log. Only the two scores below inform search.
    log = {}

    def fresh(c):
        return replace(c, panel="joint", seed=c.seed + 500_000_000)

    def supply(cases):
        tasks = list(map(fresh, cases))
        for c, r in zip(tasks, evaluate(tasks), strict=True):
            log[c] = r
            yield {"median5": r["median5"], "smooth": r["joint"]}

    _, best = tournament(key, supply)
    assert len(best) == N * len(FAMILIES)
    return log, list(map(fresh, best))


def measure(case, tape, cls):
    from causes.world import change, make_env, stack_perturbations

    noise, _, physics, spec = tape
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=case.seed)
    try:
        obs, _ = env.reset(seed=case.seed)
        act = cls().start()
        agent = act.__self__
        total = 0.0
        error = np.zeros(2)
        original = np.zeros(2)
        for t in range(1000):
            if t == spec["onset"]:
                change(env, spec)
            u = act(obs + noise[t], t)
            if agent.follow:
                # Evaluation only. The agent never sees the injected error.
                original += abs(noise[t, :2])
                error += abs(noise[t, :2] - agent.offset)
            obs, r, done, tr, _ = env.step(u)
            total += float(r)
            if done or tr:
                break
        return {
            "score": total,
            "steps": t + 1,
            "uses": agent.uses,
            "before": original.tolist(),
            "after": error.tolist(),
        }
    finally:
        env.close()


def trial(case):
    from causes.world import simulate
    from joint.policy import Joint, NoCorrection

    tape = disturbance(case)
    rows = {m: simulate(m, case.seed, tape) for m in METHODS[:3]}
    for m, cls in (("uncorrected", NoCorrection), ("joint", Joint)):
        rows[m] = measure(case, tape, cls)
    return rows


def check():
    check_earlier()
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
