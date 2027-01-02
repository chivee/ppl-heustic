"""Replay proposals where both strategies stopped before the decision."""

import json

from causes.contest import disturbance
from direct.score import insist
from loadguard.study import verify
from stride.contest import ablate, run_candidate


def investigate():
    log, _ = verify()
    out = []
    for line, (c, rows) in enumerate(log.items(), 1):
        if rows["guard"]["mass"] is not None:
            continue
        tape = disturbance(c)
        r = run_candidate(c.seed, tape, trace=True)
        insist(all(r[k] == rows["stride"][k] for k in ("steps", "score")), "different launch")
        arms = ablate(c)
        out.append(
            {
                "line": line,
                "seed": c.seed,
                "physics": tape[2],
                "stride": r,
                "median5": rows["median5"],
                "ablations": arms,
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(investigate(), indent=2, allow_nan=False))
