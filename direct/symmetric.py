"""Post-hoc diagnostic. Give v0.4.1 its own attacker, keeping the original budget."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import argparse
import json
from pathlib import Path

import numpy as np

from direct.attack import CONTROLS, FAMILIES, LANES, merit, tournament
from direct.run import seed
from direct.score import RESULTS, checked, insist, verify


def simulate_extra(job):
    from direct.rollout import simulate
    from direct.attack import tape
    c, methods = job
    perturbations = tape(c)
    return {m: simulate(m, c.seed, perturbations) for m in methods}


def case_dict(c):
    return asdict(c) | {"target": "v041"}


def run(path):
    log, picks, prev, _ = verify()
    pools = {}
    with ProcessPoolExecutor(4) as pool, path.open("x") as out:
        def evaluate(cases):
            jobs = []
            for c in cases:
                methods = (() if c in log else CONTROLS) + (() if c in prev else ("v041",))
                jobs.append((c, methods))
            old_target = []
            for c, rows in zip(cases, pool.map(simulate_extra, jobs), strict=True):
                if c in prev:
                    rows["v041"] = prev[c]
                if c in log:
                    rows.update({m: log[c][m] for m in CONTROLS})
                pools[c] = rows
                print(json.dumps(dict(case=case_dict(c), rows=rows), separators=(",", ":"),
                                 allow_nan=False), file=out)
                old_target.append(dict(raw=rows["raw"], threshold=rows["threshold"],
                                       direct=rows["v041"]))
                if len(pools) % 144 == 0:
                    print("reference search", len(pools), flush=True)
            return old_target
        old_picks = tournament(seed(RESULTS / "seed.txt"), evaluate)
        jobs = [(c, () if c in log else ("direct",)) for c in old_picks]
        for c, extra in zip(old_picks, pool.map(simulate_extra, jobs), strict=True):
            value = log[c]["direct"] if c in log else extra["direct"]
            print(json.dumps(dict(case=case_dict(c), direct=value), separators=(",", ":"),
                             allow_nan=False), file=out)


def compare(path):
    log, picks, prev, _ = verify()
    data, new = {}, {}
    with path.open() as stream:
        def read(cases):
            rows = []
            for c in cases:
                block = json.loads(next(stream))
                insist(block["case"] == case_dict(c) | {"point": list(c.point)}, "bad case")
                r = block["rows"]
                insist(set(r) == {"raw", "threshold", "v041"}, "bad methods")
                for v in r.values():
                    checked(v)
                if c in log:
                    insist(all(r[m] == log[c][m] for m in CONTROLS), "control mismatch")
                if c in prev:
                    insist(r["v041"] == prev[c], "reference mismatch")
                data[c] = r
                rows.append(dict(raw=r["raw"], threshold=r["threshold"], direct=r["v041"]))
            return rows
        olds = tournament(seed(RESULTS / "seed.txt"), read)
        for c, line in zip(olds, stream, strict=True):
            block = json.loads(line)
            insist(block["case"] == case_dict(c) | {"point": list(c.point)}, "bad selection")
            new[c] = checked(block["direct"])
            if c in log:
                insist(log[c]["direct"] == new[c], "candidate mismatch")
    insist([c.seed for c in picks] == [c.seed for c in olds], "seed mismatch")
    old_values = np.array([data[c]["v041"]["score"] for c in olds])
    scores = np.array([log[c]["direct"]["score"] for c in picks])
    d = (scores-old_values).reshape(len(FAMILIES), LANES)
    rng = np.random.default_rng(817207)
    draws = sum(g[rng.integers(LANES, size=(20000, LANES))].mean(axis=1)
                for g in d)/len(d)
    def break_old(row):
        return merit(dict(raw=row["raw"], threshold=row["threshold"], direct=row["v041"]))[0]
    common = set(log) & set(data)
    return dict(same_points=len(common), identical_selections=len(set(picks) & set(olds)),
                on_previous_attacks=dict(v041=old_values.mean(),
                    direct=np.mean([new[c]["score"] for c in olds]),
                    raw=np.mean([data[c]["raw"]["score"] for c in olds]),
                    threshold=np.mean([data[c]["threshold"]["score"] for c in olds]),
                    broken=sum(break_old(data[c]) for c in olds)),
                on_new_attacks=dict(v041=np.mean([prev[c]["score"] for c in picks]),
                    direct=scores.mean(), broken=sum(merit(log[c])[0] for c in picks)),
                own_attacker_delta=d.mean(), descriptive_interval=np.quantile(draws, [.025,.975]).tolist(),
                by_family={f: float(v.mean()) for f, v in zip(FAMILIES, d)},
                first_four={m: np.mean([(log[c][m] if m != "v041" else data[c][m])["score"]
                                       for c in log if c.trial < 4])
                            for m in ("raw","threshold","v041","direct")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--generate", action="store_true")
    p.add_argument("path", type=Path, nargs="?", default=RESULTS / "symmetric.jsonl")
    args = p.parse_args()
    if args.generate:
        run(args.path)
    print(json.dumps(compare(args.path), indent=2, allow_nan=False))
