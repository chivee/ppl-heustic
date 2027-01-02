"""Directly challenge the isolated recovery action from Rescue."""

import argparse
import json
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from blind.challenge import Case
from causes.contest import DELAY, FAMILIES, disturbance
from direct.score import insist
from glide.study import key_from as check_glide
from inertia.run import save
from inertia.score import check_record, outcome
from rescue.contest import run_candidate
from rescue.score import audit

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
N = 8
SIZE = len(FAMILIES) * N


def delta(rows):
    return rows["no_mass"]["score"] - rows["median5"]["score"]


def attack(key, evaluate):
    rng = np.random.default_rng([key, 309])
    seeds = rng.choice(500_000_000, SIZE, replace=False) + 11_000_000_000
    roots = [
        Case("reflex", FAMILIES[i // N], "median5", i % N, -1, int(s), ())
        for i, s in enumerate(seeds)
    ]
    paths = [[] for _ in roots]
    best = [None] * SIZE
    log = {}
    for start, count, sd in ((0, 4, 0.0), (4, 2, 0.24), (6, 2, 0.12)):
        jobs = []
        for i, c in enumerate(roots):
            n = 3 if c.family in DELAY else 6
            for j in range(count):
                if start:
                    x = np.asarray(best[i].point) + rng.normal(0, sd, n)
                    point = 1 - abs(x % 2 - 1)
                else:
                    point = rng.random(n)
                jobs.append(replace(c, trial=start + j, point=tuple(point)))
        for j, (c, r) in enumerate(zip(jobs, evaluate(jobs), strict=True)):
            i = j // count
            log[c] = r
            paths[i].append(c)
            if best[i] is None or delta(r) < delta(log[best[i]]):
                best[i] = c
    return log, paths, best


def trial(c):
    from causes.world import simulate

    tape = disturbance(c)
    return {
        "median5": simulate("median5", c.seed, tape),
        "no_mass": run_candidate(c.seed, tape, "no_mass"),
    }


def controls(c):
    from causes.world import simulate

    tape = disturbance(c)
    return {m: simulate(m, c.seed, tape) for m in ("raw", "threshold")}


def key_from(path):
    check_glide(ROOT.parent / "glide/results/seed.txt")
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        h, name = line.split()
        insist(sha256((ROOT.parent / name).read_bytes()).hexdigest() == h, name)
    token = path.read_text().strip()
    insist(
        sha256(token.encode()).hexdigest() == (ROOT / "seed.sha256").read_text().strip(), "bad seed"
    )
    return int(token, 16)


def verify():
    key = key_from(RESULTS / "seed.txt")
    with (RESULTS / "search.jsonl").open() as stream:

        def read(cases):
            for c in cases:
                r = json.loads(next(stream))
                check_record(c, r)
                rows = r["rows"]
                insist(set(rows) == {"median5", "no_mass"}, "methods")
                outcome(rows["median5"])
                a = rows["no_mass"]
                audit("walker", a, rows)
                insist(a["blend"] == a["reduce"] == 0 and a["first"] == a["alert"], "other action")
                yield rows

        log, paths, best = attack(key, read)
        insist(next(stream, None) is None, "unexpected points")
    insist(len({c.seed for c in log}) == SIZE and len(log) == 8 * SIZE, "seeds")
    extra = {}
    with (RESULTS / "controls.jsonl").open() as stream:
        for path, c, line in zip(paths, best, stream, strict=True):
            insist(
                {c.seed} == {v.seed for v in path} and [x.trial for x in path] == list(range(8)),
                "path",
            )
            insist(c == min(path, key=lambda v: delta(log[v])), "ranking")
            r = json.loads(line)
            check_record(c, r)
            insist(set(r["rows"]) == {"raw", "threshold"}, "other controls")
            for row in r["rows"].values():
                outcome(row)
            extra[c] = r["rows"]
    return log, paths, best, extra


def report(log, paths, best, extra):
    rng = np.random.default_rng(8112)
    draws = [rng.integers(N, size=(40000, N)) for _ in FAMILIES]

    def describe(groups):
        rows = [log[c] for g in groups for c in g]
        d = np.array([delta(r) for r in rows])
        avg = d.reshape(len(FAMILIES), N, -1).mean(-1)
        sims = sum(a[ix].mean(1) for a, ix in zip(avg, draws, strict=True)) / len(FAMILIES)
        return {
            "mean": {m: np.mean([r[m]["score"] for r in rows]) for m in ("median5", "no_mass")},
            "full": {m: sum(r[m]["steps"] == 1000 for r in rows) for m in ("median5", "no_mass")},
            "gap": d.mean(),
            "interval": np.quantile(sims, [0.025, 0.975]).tolist(),
            "wins": int((d > 0).sum()),
            "ties": int((d == 0).sum()),
            "losses": int((d < 0).sum()),
            "alerts": sum(r["no_mass"]["alert"] >= 0 for r in rows),
            "family_gap": dict(zip(FAMILIES, avg.mean(1), strict=True)),
        }

    selected = describe([[c] for c in best])
    lines = {c: i for i, c in enumerate(log, 1)}
    return {
        "selected": selected,
        "passed": selected["interval"][0] > 0,
        "first_four": describe([p[:4] for p in paths]),
        "controls": {
            m: np.mean([extra[c][m]["score"] for c in best]) for m in ("raw", "threshold")
        },
        "any_tie": sum(any(delta(log[c]) == 0 for c in p) for p in paths),
        "chosen": [lines[c] for c in best],
    }


def run(path, out):
    key = key_from(path)
    out.mkdir(mode=0o700)
    with ProcessPoolExecutor(4) as pool:

        def evaluate(jobs):
            yield from pool.map(trial, jobs)
            print("finished", len(jobs), flush=True)

        log, _, best = attack(key, evaluate)
        extra = list(pool.map(controls, best))
    key_from(path)
    save(out / "search.jsonl", ({"case": asdict(c), "rows": r} for c, r in log.items()))
    save(
        out / "controls.jsonl",
        ({"case": asdict(c), "rows": r} for c, r in zip(best, extra, strict=True)),
    )
    (out / "seed.txt").write_text(path.read_text())
    print("revealed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--key", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if not args.key:
        data = verify()
        if args.replay:
            log, _, best, extra = data
            with ProcessPoolExecutor(4) as pool:
                for c, r, x in zip(
                    best, pool.map(trial, best), pool.map(controls, best), strict=True
                ):
                    insist(log[c] == r and extra[c] == x, "replay")
            print("exact", len(best))
        else:
            print(json.dumps(report(*data), indent=2, allow_nan=False))
    elif args.output:
        run(args.key, args.output)
    else:
        token = secrets.token_hex(16)
        with args.key.open("x") as f:
            args.key.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
