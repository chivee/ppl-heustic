"""Close the loop to termination on archived development cases."""

import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from cadence.policy import Cadence
from causes.world import change, disturbance, make_env, stack_perturbations
from direct.score import insist
from drive.actions import Feedback
from drive.development.snapshots import STEP, tasks


def pilot(job):
    (i, c, w), actions = job
    noise, _delay, phys, switch = disturbance(c)
    env = stack_perturbations(make_env("Walker2d-v5"), phys, rng_seed=c.seed)
    try:
        obs, _ = env.reset(seed=c.seed)
        raw = env.unwrapped
        act = Cadence().start()
        prefix = 0.0
        for t in range(STEP):
            if t == switch["onset"]:
                change(env, switch)
            obs, r, d, tr, _ = env.step(act(obs + noise[t], t))
            prefix += float(r)
            insist(not (d or tr), "prefix")
        state = copy.copy(raw.data)
        scores = {}
        for name, v in {"original": None, **actions}.items():
            mujoco.mj_copyData(raw.data, raw.model, state)
            env.env._elapsed_steps = STEP
            branch = copy.deepcopy(act)
            a = branch.__self__
            if v is not None:
                a.engine = Feedback(a.engine, v)
            y = obs.copy()
            total = prefix
            for t in range(STEP, 1000):
                y, r, d, tr, _ = env.step(branch(y + noise[t], t))
                total += float(r)
                if d or tr:
                    break
            scores[name] = [total, t + 1]
        insist(scores["original"] == [w["score"], w["steps"]], "branch mismatch")
        return {"line": i, **switch, "scores": scores}
    finally:
        env.close()


def run(folder, alt=False):
    actions = {n: np.load(folder / f"{n}.npy")[-1] for n in ("light", "normal", "all")}
    pool = list(tasks())
    labels = np.load(folder / "data.npz")["snap"]
    if alt:
        fast = np.load(folder / "light.npy")
        safe = np.load(folder / "normal.npy")
        actions = {
            "back": fast[-1].copy(),
            "middle": fast[32].copy(),
            "trim": fast[-1].copy(),
            "norm": safe[32].copy(),
            "simple": np.array([1.3] + [0.0] * 10 + [1.0]),
        }
        actions["back"][0] -= 0.25
        actions["middle"][0] -= 0.16
        actions["trim"][-1] -= 0.11
        actions["norm"][0] -= 0.22
    rng = np.random.default_rng(364 if alt else 103)
    sample = []
    for group in (labels[:, 1] < 0.96, labels[:, 1] > 0.96):
        sample.append(
            rng.choice(
                np.where((labels[:, 20] > 4125) & group)[0], 40 if alt else 32, replace=False
            )
        )
    with ProcessPoolExecutor(4) as workers:
        for row in workers.map(pilot, [(pool[i], actions) for i in np.array(sample).T.flatten()]):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--alt" in sys.argv)
