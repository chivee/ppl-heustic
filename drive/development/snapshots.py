"""Create paired development checkpoints from earlier Cadence trajectories."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from blind.challenge import Case
from cadence.policy import Cadence
from causes.contest import EXTRA
from causes.world import change, disturbance, make_env, stack_perturbations
from direct.score import insist

ROOT = Path(__file__).resolve().parents[2]
STEP = 406


def tasks():
    with (ROOT / "cadence/results/search.jsonl").open() as f:
        for i, r in enumerate(map(json.loads, f), 1):
            c = Case(**r["case"])
            w = r["rows"]["walker"]
            if c.trial < 4 and c.family in EXTRA and w["contact"]:
                yield i, c, w


def sample(job):
    i, c, w = job
    noise, delay, phys, switch = disturbance(c)
    env = stack_perturbations(make_env("Walker2d-v5"), phys, rng_seed=c.seed)
    try:
        obs, _ = env.reset(seed=c.seed)
        act = Cadence().start()
        a = act.__self__
        raw = env.unwrapped
        hist = np.zeros((STEP, 31))
        total = 0.0
        for t in range(STEP):
            if t == switch["onset"]:
                change(env, switch)
            o = obs + noise[t]
            u = act(o, t)
            hist[t] = np.r_[
                o,
                u,
                a.mass.mean,
                a.mass.pdf.mean,
                a.mass.pdf.sd,
                a.noise,
                a.shift,
                a.pitch,
                a.position[0],
                a.tilt.bias,
            ]
            obs, reward, stop, tr, _ = env.step(u)
            total += float(reward)
            insist(not (stop or tr), "unexpected prefix")
        insist(a.trip == 210 and list(a.belief) == w["contact"], "different observation")
        q = np.zeros(59)
        q[:2] = switch["friction_scale"], switch["mass_scale"]
        q[2:11] = raw.data.qpos
        q[11:20] = raw.data.qvel
        q[20:23] = i, total, STEP
        q[23:29] = a.command
        q[31:37] = (
            a.position[0],
            a.position[1] - a.pitch,
            a.mass.mean,
            a.previous_vertical,
            a.mass.pdf.mean,
            a.load,
        )
        q[37:41] = a.belief
        q[41:45] = a.engine.phase, a.pitch, a.noise, a.shift
        q[52] = a.position[1]
        return np.r_[q, np.c_[noise[STEP:], delay[STEP:]].ravel()], hist, a.window
    finally:
        env.close()


if __name__ == "__main__":
    import sys

    with ProcessPoolExecutor(4) as pool:
        out = []
        for i, x in enumerate(pool.map(sample, tasks())):
            out.append(x)
            if (i + 1) % 48 == 0 or i == 23:
                np.savez(
                    sys.argv[1] + ".part",
                    snap=[r[0] for r in out],
                    hist=[r[1] for r in out],
                    window=[r[2] for r in out],
                )
                print(i + 1, flush=True)
    np.savez(
        sys.argv[1], snap=[r[0] for r in out], hist=[r[1] for r in out], window=[r[2] for r in out]
    )
    print(len(out))
