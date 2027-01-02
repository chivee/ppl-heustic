"""Replay decisions as ordinary episodes, without copying state or forcing actions."""

import sys
from concurrent.futures import ProcessPoolExecutor

from cadence.policy import Cadence
from direct.score import insist
from drive.contest import episode, tape
from drive.policy import Drive
from drive.score import arm, read


def replay(pair):
    name, r = pair
    c = r["case"]
    policy = Cadence() if name == "cadence" else Drive()
    if name != "cadence":
        policy.estimator = name
    actual = episode(policy, c["seed"], tape(c))
    choice = arm(r, name)
    expect = r["scores"][choice]
    insist(
        (actual["score"], actual["steps"]) == (expect["score"], expect["steps"]),
        f"replay failed {c['seed']} {name}",
    )
    if name != "cadence":
        insist(
            (
                not actual["estimates"]
                and not r["estimates"]
                or actual["estimates"] == {key: tuple(v) for key, v in r["estimates"].items()}
            )
            and actual["selected"] == (choice if r["estimates"] else None),
            "decision",
        )
    return True


def jobs(rows):
    for i, r in enumerate(rows):
        yield "recent", r
        if i % 16 == 0 or arm(r, "impulse") != arm(r, "recent"):
            yield "impulse", r
        if i % 16 == 0:
            yield "cadence", r


if __name__ == "__main__":
    rows = read()
    if len(sys.argv) > 1:
        r = rows[int(sys.argv[1]) - 1]
        for name in ("cadence", "impulse", "hybrid", "short", "recent"):
            print(name, replay((name, r)))
    else:
        with ProcessPoolExecutor(4) as pool:
            print(sum(pool.map(replay, jobs(rows))), "matched")
