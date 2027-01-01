"""Supplementary attack on the earlier response trigger. Reuse v0.4 controls."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import json
import hashlib
import secrets
import numpy as np
from blind.challenge import Case
from robust.challenge import BUDGET, SEARCH, merit

ROOT = Path(__file__).resolve().parent
FAMILIES = ("permanent", "intermittent", "blocks")
LANES, REPEATS = 16, 4
TEST = SEARCH + ("v040",)


def tape(c):
    a, b, d = c.point
    rng = np.random.default_rng([c.seed, 902])
    t = np.arange(1000)
    start = 15 + int(a*185)
    if c.family == "permanent":
        return t >= start
    if c.family == "intermittent":
        return (t >= start) & (rng.random(1000) < .2+.7*b)
    if c.family == "blocks":
        period = 45 + int(160*b)
        return (t >= start) & ((t-start) % period < period*(.20+.65*d))
    raise ValueError(c.family)


def run_case(c):
    from robust.episode import play, make_env, stack_perturbations
    from response.policy import CompensatedWalker
    delay = tape(c)
    zeros = np.zeros((1000, 17))
    methods = SEARCH if c.panel == "search" else TEST
    results = {}
    for method in methods:
        if method != "full":
            name = "full" if method == "v040" else method
            results[method] = play(name, c.seed, zeros, delay, {})
            continue
        env = stack_perturbations(make_env("Walker2d-v5"), {}, rng_seed=c.seed)
        try:
            o, _ = env.reset(seed=c.seed)
            act = CompensatedWalker().start()
            score, last = 0., np.zeros(6)
            for t in range(1000):
                u = act(o + zeros[t], t)
                o, r, done, timeout, _ = env.step(last if delay[t] else u)
                last = u
                score += float(r)
                if done or timeout:
                    break
            results[method] = dict(score=score, steps=t+1)
        finally:
            env.close()
    return results


def schedule(key, evaluate):
    rng = np.random.default_rng([key, 501])
    size = len(FAMILIES)*LANES
    seeds = rng.choice(500_000_000, size*(1+REPEATS), replace=False)+3_700_000_000
    best = [None]*size
    for generation, count in enumerate(BUDGET):
        jobs = []
        for i in range(size):
            for j in range(count):
                if generation == 0:
                    p = rng.random(3)
                else:
                    p = best[i][0].point + rng.normal(0, .24/generation, 3)
                    p = 1-abs(p % 2-1)
                jobs.append(Case("search", FAMILIES[i//LANES], "full", i % LANES,
                                 sum(BUDGET[:generation])+j, int(seeds[i]), tuple(p)))
        for j, (c, data) in enumerate(zip(jobs, evaluate(jobs), strict=True)):
            i = j//count
            value = merit(data)
            if best[i] is None or best[i][1] < value:
                best[i] = c, value
    selected = [c for c, _ in best]
    fresh = [replace(c, panel="fresh", seed=int(seeds[size+i*REPEATS+j]), trial=j)
             for i, c in enumerate(selected) for j in range(REPEATS)]
    evaluate(fresh)
    return selected, fresh


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check():
    for row in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, name = row.split()
        if sha((ROOT.parent / name).read_bytes()) != digest:
            raise ValueError(name)


def read_key(path):
    token = path.read_text().strip()
    if sha(token.encode()) != (ROOT / "key.sha256").read_text().strip():
        raise ValueError("uncommitted seed")
    return int(token, 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", type=Path)
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    check()
    if args.folder is None:
        with args.key.open("x") as f:
            args.key.chmod(0o600)
            token = secrets.token_hex(16)
            print(token, file=f)
        print(sha(token.encode()))
    else:
        key = read_key(args.key)
        args.folder.mkdir(mode=0o700, exist_ok=False)
        records = []
        with ProcessPoolExecutor(4) as pool:
            def evaluate(jobs):
                batch = []
                for c, data in zip(jobs, pool.map(run_case, jobs), strict=True):
                    records.append(dict(case=asdict(c), rows=data))
                    batch.append(data)
                    if len(records) % 48 == 0:
                        print(c.panel, len(records), flush=True)
                return batch
            schedule(key, evaluate)
        check()
        with (args.folder / "episodes.jsonl").open("x") as f:
            for record in records:
                print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f)
        (args.folder / "key.txt").write_text(args.key.read_text())
