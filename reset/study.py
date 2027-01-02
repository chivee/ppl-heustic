"""One held-out stress test with all three perturbations present."""

import argparse
import json
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from blind.challenge import Case
from causes.contest import disturbance
from direct.score import insist
from inertia.run import save
from inertia.score import check_record, outcome
from joint.study import check as prior_check
from joint.study import measure

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
N = 32
METHODS = ("raw", "threshold", "median5", "uncorrected", "joint", "reset")


def search(key, evaluate):
    rng = np.random.default_rng([key, 611])
    seeds = rng.choice(500_000_000, N, replace=False)
    cases = [
        Case("reset", "combined", "median5", i, -1, int(s) + 9_500_000_000, ())
        for i, s in enumerate(seeds)
    ]
    best = [None] * N
    log = {}

    def gap(c):
        return log[c]["median5"]["score"] - log[c]["reset"]["score"]

    for first, count, sd in ((0, 4, 0.0), (4, 2, 0.24), (6, 2, 0.12)):
        jobs = []
        for i, root in enumerate(cases):
            for j in range(count):
                if first:
                    v = np.asarray(best[i].point) + rng.normal(0.0, sd, 6)
                    point = 1 - abs(v % 2 - 1)
                else:
                    point = rng.random(6)
                jobs.append(replace(root, trial=first + j, point=tuple(point)))
        for c, r in zip(jobs, evaluate(jobs), strict=True):
            log[c] = r
            old = best[c.lane]
            if old is None or gap(c) > gap(old):
                best[c.lane] = c
    return log, best


def trial(c):
    from causes.world import simulate
    from joint.policy import Joint, NoCorrection
    from reset.policy import Reset

    tape = disturbance(c)
    rows = {m: simulate(m, c.seed, tape) for m in METHODS[:3]}
    rows["uncorrected"] = measure(c, tape, NoCorrection)
    for name, cls in (("joint", Joint), ("reset", Reset)):
        rows[name] = observed(c, tape, cls)
    return rows


def observed(c, tape, cls):
    end = tape[3]["onset"] + int(150 * c.point[4]) - 75 + 160
    later = []

    class Tracker(cls):
        def _act_one(self, obs, step):
            u = super()._act_one(obs, step)
            if self.follow and 10 <= step - end < 50:
                later.append(abs(tape[0][step, :2] - self.offset))
            return u

    r = measure(c, tape, Tracker)
    r["later"] = np.mean(later, axis=0).tolist() if later else None
    r["count"] = len(later)
    return r


def check():
    prior_check()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, name = line.split()
        insist(sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest, name)


def read_key(path):
    token = path.read_text().strip()
    insist(
        sha256(token.encode()).hexdigest() == (ROOT / "seed.sha256").read_text().strip(),
        "wrong commitment",
    )
    return int(token, 16)


def verify(folder=RESULTS):
    check()
    key = read_key(folder / "seed.txt")
    with (folder / "search.jsonl").open() as f:

        def load(jobs):
            for c in jobs:
                record = json.loads(next(f))
                check_record(c, record)
                r = record["rows"]
                insist(set(r) == set(METHODS), "missing baseline")
                for m in METHODS:
                    outcome({k: r[m][k] for k in ("steps", "score")})
                for m in METHODS[3:]:
                    n = r[m]["uses"]
                    insist(type(n) is int and 0 <= n <= max(r[m]["steps"] - 80, 0), "bad count")
                    for k in ("before", "after"):
                        a = np.asarray(r[m][k])
                        insist(
                            a.shape == (2,) and np.isfinite(a).all() and (a >= 0).all(), "bad error"
                        )
                    if m != "uncorrected":
                        t = r[m]["count"]
                        insist(type(t) is int and 0 <= t <= min(n, 40), "window")
                        if t:
                            a = np.asarray(r[m]["later"])
                            insist(
                                a.shape == (2,) and np.isfinite(a).all() and (a >= 0).all(),
                                "late error",
                            )
                        else:
                            insist(r[m]["later"] is None, "missingness")
                yield r

        log, picks = search(key, load)
        insist(next(f, None) is None, "unused observations")
    insist(len(log) == 8 * N and len({c.seed for c in log}) == N, "bad panel")
    for c in picks:
        path = [x for x in log if x.seed == c.seed]
        insist([x.trial for x in path] == list(range(8)), "changed budget")
        insist(
            c == min(path, key=lambda x: log[x]["reset"]["score"] - log[x]["median5"]["score"]),
            "wrong choice",
        )
    return log, picks


def report(log, cases):
    scores = np.array([[log[c][m]["score"] for m in METHODS] for c in cases])
    delta = (scores[:, -1:] - scores[:, :-1]).reshape(N, -1, len(METHODS) - 1).mean(1)
    ix = np.random.default_rng(8192).integers(N, size=(40000, N))
    lo, hi = np.quantile(delta[ix].mean(1), [0.005, 0.995], axis=0)
    shared = [c for c in cases if all(log[c][m]["count"] == 40 for m in ("joint", "reset"))]
    return {
        "n": len(cases),
        "means": dict(zip(METHODS, scores.mean(0), strict=True)),
        "full": {m: sum(log[c][m]["steps"] == 1000 for c in cases) for m in METHODS},
        "wins_all": int(np.sum(scores[:, -1] > scores[:, :3].max(1))),
        "comparisons": {
            m: {
                "mean": delta[:, i].mean(),
                "low": lo[i],
                "high": hi[i],
                "pass": bool(lo[i] > 0),
                "wins": int(sum(scores[:, -1] > scores[:, i])),
                "ties": int(sum(scores[:, -1] == scores[:, i])),
            }
            for i, m in enumerate(METHODS[:-1])
        },
        "complete_windows": len(shared),
        "late_errors": {
            m: np.mean([log[c][m]["later"] for c in shared], axis=0).tolist() if shared else None
            for m in ("joint", "reset")
        },
    }


def summary(log, picks):
    lines = {c: i for i, c in enumerate(log, 1)}
    return {
        "attacked": report(log, picks),
        "initial": report(log, [c for c in log if c.trial < 4]),
        "selection": [
            {
                "seed": c.seed,
                "line": lines[c],
                "path": [i for x, i in lines.items() if x.seed == c.seed],
            }
            for c in picks
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--key", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.key is None:
        log, picks = verify()
        if args.replay:
            with ProcessPoolExecutor(4) as pool:
                for c, r in zip(picks, pool.map(trial, picks), strict=True):
                    insist(log[c] == r, "replay drift")
        print(json.dumps(summary(log, picks), indent=2, allow_nan=False))
    elif args.output is None:
        token = secrets.token_hex(16)
        with args.key.open("x") as f:
            args.key.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        check()
        key = read_key(args.key)
        args.output.mkdir(mode=0o700, exist_ok=False)
        with ProcessPoolExecutor(4) as pool:

            def evaluate(jobs):
                for i, r in enumerate(pool.map(trial, jobs), 1):
                    if i % 32 == 0:
                        print(i, "of", len(jobs), flush=True)
                    yield r

            log, _ = search(key, evaluate)
        check()
        save(args.output / "search.jsonl", ({"case": asdict(c), "rows": r} for c, r in log.items()))
        (args.output / "seed.txt").write_text(args.key.read_text())
