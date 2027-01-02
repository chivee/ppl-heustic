"""Offline probe of one selected case with short-term gain and eventual loss."""

import csv
import sys

import numpy as np

from balance.policy import Balance
from balance.score import verify
from causes.contest import disturbance
from causes.world import make_env
from direct.score import insist
from estimator.controls import Point

LINE = 200


def trajectory(c, actor, expected):
    noise, delay, physics, switch = disturbance(c)
    insist(not physics and switch is None, "unexpected intervention")
    env = make_env("Walker2d-v5")
    act = actor.start()
    last = np.zeros(6)
    total = 0.0
    try:
        obs, _ = env.reset(seed=c.seed)
        out = [(total, obs[0], obs[1])]
        for t in range(1000):
            u = act(obs + noise[t], t)
            obs, r, done, tr, _ = env.step(last if delay[t] else u)
            last = u
            total += float(r)
            out.append((total, obs[0], obs[1]))
            if done or tr:
                break
        insist(expected["score"] == total and expected["steps"] == t + 1, "example mismatch")
    finally:
        env.close()
    return out


def main():
    log, _, best, _ = verify()
    c = list(log)[LINE - 1]
    insist(c in best["median5"] and c.seed == 13551105382, "wrong example")
    a = trajectory(c, Point(5), log[c]["median5"])
    b = trajectory(c, Balance(), log[c]["walker"])
    t = log[c]["walker"]["events"][0][0]
    insist(a[: t + 1] == b[: t + 1] and t == 298, "different prefix")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        ("steps", "median", "height", "pitch", "balance", "balance_height", "balance_pitch")
    )
    for i, v in enumerate(a):
        out.writerow((i, *v, *(b[i] if i < len(b) else ("", "", ""))))


if __name__ == "__main__":
    main()
