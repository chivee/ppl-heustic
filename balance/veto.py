"""Post-reveal intervention-timing check. Re-rank only the original eight proposals."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from balance.contest import RESULTS, run_candidate
from balance.score import verify
from causes.contest import CONTROLS, TARGETS, disturbance, rank
from causes.score import broken, objective
from direct.score import insist

CUTS = (0, 210, 450, 720, 1000)


def reject(row, cut):
    return bool(row["events"] and row["events"][0][0] < cut)


def rerank(log, paths, cut):
    # Before the first pulse, when no phase controller has been activated,
    # commands are exactly those of median5. If we decline the first pulse,
    # irrevocably keep the baseline, including after the gait decision time.
    rows = {
        c: r | {"walker": r["median5"]} if reject(r["walker"], cut) else r for c, r in log.items()
    }
    result = {}
    for name in TARGETS:
        cases = [max(path, key=lambda c: rank(rows[c], name)) for path in paths[name]]
        check = [max(path, key=lambda c: objective(rows[c], name)) for path in paths[name]]
        insist(cases == check, "rank mismatch")
        gaps = np.array(
            [[rows[c]["walker"]["score"] - rows[c][m]["score"] for m in CONTROLS] for c in cases]
        )
        result[name] = {
            "means": dict(zip(CONTROLS, gaps.mean(0), strict=True)),
            "broken": sum(broken(rows[c]) for c in cases),
            "wins_median": int(sum(gaps[:, 2] > 0)),
            "losses_median": int(sum(gaps[:, 2] < 0)),
        }
    return result


def audit_one(task):
    from balance import policy
    from balance.safety import Guard

    i, c, cut = task

    class Guarded(Guard):
        def trigger(self, t, f, agent, proactive=True):
            choice = super().trigger(t, f, agent, proactive)
            if choice and t < cut:
                self.declined = True
                agent.use_route = False
                return None
            return choice

    class Veto(policy.Balance):
        def _begin(self, o):
            super()._begin(o)
            self.guard = Guarded()

    with patch.object(policy, "Balance", Veto):
        r = run_candidate(c.seed, disturbance(c))
    return {"line": i, "seed": c.seed, "cut": cut, "steps": r["steps"], "score": r["score"]}


def jobs(log, best):
    picked = {c for group in best.values() for c in group if broken(log[c])}
    for i, c in enumerate(log, 1):
        if c in picked:
            for cut in CUTS[1:]:
                yield i, c, cut


def summarize(log, paths, best, checks):
    for (i, c, cut), r in zip(jobs(log, best), checks, strict=True):
        w = log[c]["walker"]
        base = log[c]["median5"] if reject(w, cut) else w
        insist(
            r
            == {
                "line": i,
                "seed": c.seed,
                "cut": cut,
                "steps": base["steps"],
                "score": base["score"],
            },
            "unexpected veto replay",
        )
    return {str(cut): rerank(log, paths, cut) for cut in CUTS}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    args = p.parse_args()
    log, paths, best, _ = verify()
    if args.simulate:
        with ProcessPoolExecutor(2) as pool:
            for row in pool.map(audit_one, jobs(log, best)):
                print(json.dumps(row, separators=(",", ":"), allow_nan=False))
    else:
        with (RESULTS / "veto_replay.jsonl").open() as f:
            print(
                json.dumps(
                    summarize(log, paths, best, map(json.loads, f)), indent=2, allow_nan=False
                )
            )
