"""Re-evaluate Plateau on the same proposals. No new adversarial mutations."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from balance.analysis import gains
from cadence.analysis import reason as switch
from cadence.contest import RESULTS
from cadence.score import verify
from causes.contest import CONTROLS, TARGETS, disturbance, rank
from direct.score import insist
from outlook.report import scalar
from plateau.contest import run_candidate


def jobs(log):
    for i, (c, r) in enumerate(log.items(), 1):
        if switch(r["walker"]):
            yield i, c


def task(pair):
    i, c = pair
    return {"line": i, "plateau": run_candidate(c.seed, disturbance(c))}


def summarize(log, paths, best, extra, rows):
    previous = {}
    for (i, c), entry in zip(jobs(log), rows, strict=True):
        insist(i == entry["line"], "point order")
        w = entry["plateau"]
        new = log[c]["walker"]
        key = switch(new)
        if c in extra:
            alt = extra[c]["original"]
            insist(w == {k: alt[k] for k in w}, "different from paired control")
        if key != "drop":
            insist(
                w["trip"] == 210 and new["score"] == log[c]["median5"]["score"], "unexpected phase"
            )
        else:
            insist(w["events"] and w["opportunity"] == new["opportunity"], "missing recovery")
        previous[c] = w

    def rerank(mode, name):
        def lookup(c):
            r = log[c]
            if c in previous and mode in ("plateau", switch(r["walker"])):
                return r | {"walker": previous[c]}
            return r

        picks = [max(path, key=lambda c: rank(lookup(c), name)) for path in paths[name]]
        if mode == "cadence":
            insist(picks == best[name], "ranking changed")
        return {
            "repicked": sum(a != b for a, b in zip(picks, best[name], strict=True)),
            **{
                m: sum(lookup(c)["walker"]["score"] - log[c][m]["score"] for c in picks)
                / len(picks)
                for m in CONTROLS
            },
        }

    def selected(cs):
        group = defaultdict(list)
        for c in cs:
            if c in previous:
                w = log[c]["walker"]
                group[switch(w)].append((w, previous[c]))
        return {k: gains(*zip(*v)) for k, v in group.items()}

    return {
        "matched": len(previous),
        "selected": {t: selected(best[t]) for t in TARGETS},
        "fixed_paths": {
            k: {t: rerank(k, t) for t in TARGETS}
            for k in ("plateau", "drop", "lag", "drift", "both", "cadence")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    data = verify()
    if p.parse_args().simulate:
        with ProcessPoolExecutor(4) as pool:
            for r in pool.map(task, jobs(data[0])):
                print(json.dumps(r, separators=(",", ":"), allow_nan=False))
    else:
        with (RESULTS / "matched.jsonl").open() as stream:
            print(
                json.dumps(
                    summarize(*data, map(json.loads, stream)),
                    indent=2,
                    default=scalar,
                    allow_nan=False,
                )
            )
