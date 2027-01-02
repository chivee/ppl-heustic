"""Separate experiment on a friction switch. Single, fixed attack objective."""

import argparse
import json
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from causes.contest import CONTROLS, disturbance
from direct.score import insist
from inertia.run import save
from inertia.score import check_record, outcome
from rescue.contest import check as prior
from reset.study import search as previous

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
METHODS = (*CONTROLS, "glide")


def adapted(c):
    return replace(c, seed=c.seed + 1_000_000_000, panel="glide", family="surface")


def search(key, evaluate):
    def batch(cases):
        for rows in evaluate([adapted(c) for c in cases]):
            yield rows | {"reset": rows["glide"]}

    log, best = previous(key, batch)
    return {adapted(c): {m: r[m] for m in METHODS} for c, r in log.items()}, [
        adapted(c) for c in best
    ]


def trial(c):
    from causes import world
    from rescue.development.transfer import Quiet

    tape = disturbance(c)
    rows = {m: world.simulate(m, c.seed, tape) for m in CONTROLS}
    act = Quiet().start()
    a = act.__self__
    a.step = 380
    a.gradual = True
    a.maximum = 0.75
    with patch.object(world, "controller", return_value=act):
        r = world.simulate("glide", c.seed, tape)
    if a.switched < 0:
        insist(r == rows["median5"], "unexpected intervention")
    rows["glide"] = r | {"first": a.switched}
    return rows


def key_from(path):
    prior()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        h, name = line.split()
        insist(sha256((ROOT.parent / name).read_bytes()).hexdigest() == h, name)
    token = path.read_text().strip()
    insist(
        sha256(token.encode()).hexdigest() == (ROOT / "seed.sha256").read_text().strip(),
        "wrong key",
    )
    return int(token, 16)


def verify():
    key = key_from(RESULTS / "seed.txt")
    with (RESULTS / "search.jsonl").open() as f:

        def read(cases):
            for c in cases:
                r = json.loads(next(f))
                check_record(c, r)
                insist(set(r["rows"]) == set(METHODS), "method")
                for m in CONTROLS:
                    outcome(r["rows"][m])
                row = dict(r["rows"]["glide"])
                t = row.pop("first")
                outcome(row)
                insist(t == -1 or 380 <= t < row["steps"], "switch time")
                if t < 0:
                    insist(row == r["rows"]["median5"], "changed baseline")
                yield r["rows"]

        log, best = search(key, read)
        insist(next(f, None) is None, "extra records")
    insist(len(log) == 256 and len({c.seed for c in log}) == len(best) == 32, "wrong sample size")
    for i, c in enumerate(best):
        group = [v for v in log if v.lane == i]
        insist(
            [q.trial for q in group] == list(range(8)) and {q.seed for q in group} == {c.seed},
            "mixed lane",
        )
        insist(
            c == max(group, key=lambda v: log[v]["median5"]["score"] - log[v]["glide"]["score"]),
            "wrong selection",
        )
    return log, best


def report(log, best):
    rng = np.random.default_rng(17341)
    draws = rng.integers(32, size=(40000, 32))

    def summarize(group):
        means = {m: np.mean([log[c][m]["score"] for c in group]) for m in METHODS}
        gap = np.array([log[c]["glide"]["score"] - log[c]["median5"]["score"] for c in group])
        lane = np.array([gap[[c.lane == i for c in group]].mean() for i in range(32)])
        return {
            "mean": means,
            "full": {m: sum(log[c][m]["steps"] == 1000 for c in group) for m in METHODS},
            "activated": sum(log[c]["glide"]["first"] >= 0 for c in group),
            "wins": int((gap > 0).sum()),
            "ties": int((gap == 0).sum()),
            "losses": int((gap < 0).sum()),
            "gap": gap.mean(),
            "interval": np.quantile(lane[draws].mean(1), [0.025, 0.975]).tolist(),
        }

    selected = summarize(best)
    lines = {c: i for i, c in enumerate(log, 1)}
    return {
        "selected": selected,
        "passed": selected["interval"][0] > 0,
        "first_four": summarize([c for c in log if c.trial < 4]),
        "lines": [lines[c] for c in best],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--key", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if not args.key:
        log, best = verify()
        if args.replay:
            with ProcessPoolExecutor(4) as pool:
                for c, r in zip(best, pool.map(trial, best), strict=True):
                    insist(log[c] == r, "replay")
            print("exact", len(best))
        else:
            print(json.dumps(report(log, best), indent=2, allow_nan=False))
    elif not args.output:
        token = secrets.token_hex(16)
        with args.key.open("x") as f:
            args.key.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        k = key_from(args.key)
        args.output.mkdir(mode=0o700)
        with ProcessPoolExecutor(2) as pool:
            log, _ = search(k, lambda batch: pool.map(trial, batch))
        key_from(args.key)
        save(args.output / "search.jsonl", ({"case": asdict(c), "rows": r} for c, r in log.items()))
        (args.output / "seed.txt").write_text(args.key.read_text())
