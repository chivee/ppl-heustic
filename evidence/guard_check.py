"""Retrospective replays only. Never included in the blind statistics."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from estimator.study import ROOT, setup
from evidence.guarded import Guarded
from evidence.score import load
from blind.sim import make_env, stack_perturbations


def replay(record):
    spec = record["spec"]
    noise, delay, physics = setup(spec)
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=spec["seed"])
    try:
        obs, _ = env.reset(seed=spec["seed"])
        act = Guarded().start()
        last = np.zeros(6)
        score = 0.0
        first = None
        for t in range(1000):
            if t == spec.get("onset"):
                import mujoco
                from hl_audit.perturbations import apply_physics_scales

                base = env.unwrapped
                apply_physics_scales(
                    base.model,
                    env._scratch_data,
                    env._snap,
                    friction_scale=1.0,
                    mass_scale=spec["mass"],
                )
                mujoco.mj_forward(base.model, base.data)
            u = act(obs + noise[t], t)
            if first is None and act.__self__.mass.accelerated:
                first = t
            obs, reward, done, truncated, _ = env.step(last if delay[t] else u)
            score += float(reward)
            last = u
            if done or truncated:
                break
        result = dict(score=score, steps=t + 1)
        if first is None and result != record["rows"]["adaptive"]:
            raise ValueError("untriggered path changed")
        if first == 0 and "quick" in record["rows"] and result != record["rows"]["quick"]:
            raise ValueError("accelerated path changed")
        return dict(
            seed=spec["seed"], group=record.get("origin", spec["family"]), first=first, **result
        )
    finally:
        env.close()


if __name__ == "__main__":
    dev = [json.loads(s) for s in (ROOT / "results/development.jsonl").read_text().splitlines()]
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(replay, dev + load()):
            print(json.dumps(r, separators=(",", ":"), allow_nan=False))
