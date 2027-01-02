"""Evaluate local prediction off-policy on independent pairs of simulator states."""

import json

import gymnasium as gym
import mujoco
import numpy as np

from stride.development.identify import cycles, fit, lqr
from stride.tracker import REF, SIZE, K


def advance(model, data, state, command):
    data.qpos[0] = 0
    data.qpos[1:] = state[:8]
    data.qvel[:] = state[8:]
    data.ctrl[:] = command
    data.qacc_warmstart[:] = 0
    mujoco.mj_step(model, data, nstep=4)
    return np.r_[data.qpos[1:], data.qvel]


def measure(ref, dynamics, n=32):
    """Forecast the difference between two rollouts to remove reference drift."""
    rng = np.random.default_rng(911716)
    # Same quadratic state weights as identify.lqr, in physical coordinates.
    unit = np.array([0.08, 0.16] + [0.18, 0.23, 0.30] * 2 + [1.3, 1.2, 3.7] + [5.0, 6.0, 8.0] * 2)
    errors = {h: [] for h in (1, 5)}
    with gym.make("Walker2d-v5") as env:
        env.reset(seed=93)
        d, m = env.unwrapped.data, env.unwrapped.model
        for i, base in enumerate(ref):
            for _ in range(n):
                origin = np.r_[base[:8], base[23:]]
                delta = unit * 0.23 * rng.standard_normal(17)
                x = origin + delta
                forecast = delta
                passive = delta
                for step in range(5):
                    j = (i + step) % SIZE
                    u = ref[j, 17:23]
                    v = np.clip(u + rng.normal(0, 0.19, 6), -1, 1)
                    x = advance(m, d, x, v)
                    origin = advance(m, d, origin, u)
                    forecast = dynamics[j] @ np.r_[forecast, v - u]
                    passive = dynamics[j, :, :17] @ passive
                    if step + 1 in errors:
                        diff = x - origin
                        errors[step + 1].append(
                            [(diff - pred) / unit for pred in (0.0, delta, passive, forecast)]
                        )
    return {
        h: dict(
            zip(
                ("zero", "unchanged", "state_only", "state_and_action"),
                np.sqrt(np.square(rows).mean((0, 2))),
                strict=True,
            )
        )
        for h, rows in errors.items()
    }


def validate():
    records = np.concatenate([cycles(i) for i in range(24)])
    ref = records.mean(0)
    model = fit(ref, 1.0, 450)
    np.testing.assert_array_equal(ref[:, :23], REF)
    np.testing.assert_array_equal(lqr(ref, model, 0.13), K)
    return {"cycles": len(records), "pairs": SIZE * 32, "scaled_rmse": measure(ref, model)}


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2, allow_nan=False))
