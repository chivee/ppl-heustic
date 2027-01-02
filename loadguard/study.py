"""Direct same-seed attack on a load-dependent choice to keep the initial controller."""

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
from reset.study import search as previous
from sole.study import check as prior

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
METHODS = (*CONTROLS, "stride", "never", "short_gate", "guard")


def adapted(c):
    return replace(c, seed=c.seed + 3_500_000_000, panel="guard", family="traction")


def search(key, evaluate):
    def batch(cases):
        for rows in evaluate([adapted(c) for c in cases]):
            yield rows | {"reset": rows["guard"]}

    log, best = previous(key, batch)
    return {adapted(c): {m: r[m] for m in METHODS} for c, r in log.items()}, [
        adapted(c) for c in best
    ]


def trial(c):
    from causes import world
    from stride.development.guard import LoadGuard
    from stride.policy import Stride

    class MedianGate(LoadGuard):
        def _response(self, o, t):
            super()._response(o, t)
            if t == 250:
                self.track_phase = self.mass.mean <= 1.05
                self.short = float(self.mass.mean)

    data = disturbance(c)
    rows = {m: world.simulate(m, c.seed, data) for m in CONTROLS}
    for m, cls in (
        ("stride", Stride),
        ("never", Stride),
        ("short_gate", MedianGate),
        ("guard", LoadGuard),
    ):
        act = cls().start()
        a = act.__self__
        if m == "never":
            a.track_phase = False
        with patch.object(world, "controller", return_value=act):
            row = world.simulate("guard", c.seed, data)
        if m == "short_gate":
            seen = a.decision
            short = getattr(a, "short", None)
        if m == "guard":
            insist(seen == a.decision, "different pre-decision history")
            row["mass"] = None if seen is None else [*seen, short]
        rows[m] = row
    audit(rows)
    return rows


def audit(rows):
    insist(set(rows) == set(METHODS), "method")
    for m in METHODS[:-1]:
        outcome(rows[m])
    y = dict(rows["guard"])
    v = y.pop("mass")
    outcome(y)
    insist((v is None) == (y["steps"] <= 250), "missing mass")
    if v is None:
        insist(all(y == rows[m] for m in ("stride", "never", "short_gate")), "early change")
    else:
        mean, sd, short = v
        insist(0.759 <= mean <= 1.241 and 0.76 <= short <= 1.24 and 0 <= sd <= 0.241, "estimates")
        insist(y == rows["never" if mean > 1.05 else "stride"], "posterior branch")
        insist(rows["short_gate"] == rows["never" if short > 1.05 else "stride"], "median branch")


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
                audit(r["rows"])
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
            c == max(group, key=lambda v: log[v]["median5"]["score"] - log[v]["guard"]["score"]),
            "wrong selection",
        )
    return log, best


def report(log, best):
    draws = np.random.default_rng(219977).integers(32, size=(50000, 32))

    def delta(c, m):
        return log[c]["guard"]["score"] - log[c][m]["score"]

    def summarize(group):
        data = [log[c] for c in group]
        measured = [
            (disturbance(c)[2]["mass_scale"], log[c]["guard"]["mass"])
            for c in group
            if log[c]["guard"]["mass"] is not None
        ]
        return {
            "n": len(data),
            "measured": len(measured),
            "hold": sum(v[0] > 1.05 for y, v in measured),
            "heavy": sum(y > 1.05 for y, v in measured),
            "true_positive": sum(y > 1.05 and v[0] > 1.05 for y, v in measured),
            "mae": {
                k: np.mean([abs(y - v[j]) for y, v in measured])
                for j, k in ((0, "posterior"), (2, "median5"))
            }
            if measured
            else {},
            "mean": {m: np.mean([r[m]["score"] for r in data]) for m in METHODS},
            "full": {m: sum(r[m]["steps"] == 1000 for r in data) for m in METHODS},
            "wins": {m: sum(delta(c, m) > 0 for c in group) for m in METHODS[:-1]},
            "losses": {m: sum(delta(c, m) < 0 for c in group) for m in METHODS[:-1]},
        }

    comparisons = {}
    for m in METHODS[:-1]:
        d = np.array([delta(c, m) for c in best])
        low, high = np.quantile(d[draws].mean(1), [0.05 / 12, 1 - 0.05 / 12])
        comparisons[m] = {
            "mean": d.mean(),
            "low": low,
            "high": high,
            "pass": bool(low > 0 and d.mean() > 0),
        }
    lines = {c: i for i, c in enumerate(log, 1)}
    first = [c for c in log if c.trial < 4]
    slices = {}
    for label, group in (("first_four", first), ("selected", best)):
        for k in ("light", "central", "heavy"):

            def band(c):
                y = disturbance(c)[2]["mass_scale"]
                return "light" if y < 0.95 else "heavy" if y > 1.05 else "central"

            subset = [c for c in group if band(c) == k]
            if subset:
                slices[label + "_" + k] = summarize(subset)
    return {
        "lines": [lines[c] for c in best],
        "first_four": summarize(first),
        "selected": summarize(best),
        "comparisons": comparisons,
        "slices": slices,
        "success": all(test["pass"] for test in comparisons.values()),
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
        with ProcessPoolExecutor(4) as pool:

            def batch(jobs):
                for i, row in enumerate(pool.map(trial, jobs), 1):
                    if i % 32 == 0:
                        print(i, "of", len(jobs), flush=True)
                    yield row

            log, _ = search(k, batch)
        key_from(args.key)
        save(args.output / "search.jsonl", ({"case": asdict(c), "rows": r} for c, r in log.items()))
        (args.output / "seed.txt").write_text(args.key.read_text())
        print("revealed", flush=True)
