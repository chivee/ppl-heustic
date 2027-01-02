"""All Walker2d-v5 rows of the third-party Exp 1 sweep, without neural baselines."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor

from envpool.mujoco.gym.heuristic import Walker2d
from hl_audit.perturbations import DEFAULT_SWEEPS, wrap_env
from hl_audit.rollout import make_env, run_episode

from drive.policy import Drive


def jobs():
    for name, values in [*DEFAULT_SWEEPS.items(), ("combined", [None])]:
        for v in values:
            for seed in range(10):
                yield name, v, seed


def play(job):
    name, v, seed = job
    scores = []
    for kind in ("raw", "drive"):
        env = wrap_env(make_env("Walker2d-v5"), name, value=v, rng_seed=seed)
        try:
            if kind == "raw":
                code = Walker2d()

                def act(o, t, code=code):
                    return code(o[None], t)[0]
            else:
                act = Drive().start()
            r = run_episode(env, act, seed=seed, max_steps=1000)
            scores.extend((r.return_, r.length))
        finally:
            env.close()
    return (*job, *scores, act.__self__.selected or "-")


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["condition", "value", "seed", "hl", "hl_steps", "drive", "drive_steps", "choice"]
    )
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(play, jobs()):
            writer.writerow(row)
