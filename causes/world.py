"""Evaluator side only. Every rollout starts afresh, even in ablation runs."""

import numpy as np

from blind.sim import make_env, player, stack_perturbations
from causes.contest import METHODS, disturbance
from causes.policy import Walker
from estimator.controls import Point
from inertia.policy import Adaptive


class NoGrip(Walker):
    def _response(self, o, step):
        super()._response(o, step)
        self.grip.low = self.grip.high = 0.25
        self.grip.running = 1.0


class NoTilt(Walker):
    def _begin(self, o):
        super()._begin(o)
        self.tilt.observe = lambda *args: None


class NoRelax(Walker):
    def _response(self, o, step):
        super()._response(o, step)
        self.relax = False


class NoFast(Walker):
    allow_fast = False


EXTRA_METHODS = {
    "release": Adaptive,
    "no_grip": NoGrip,
    "no_tilt": NoTilt,
    "no_relax": NoRelax,
    "no_fast": NoFast,
}


def controller(name):
    if name in ("raw", "threshold"):
        return player(name)[0]
    if name == "median5":
        return Point(5).start()
    return (Walker if name == "walker" else EXTRA_METHODS[name])().start()


def change(env, spec):
    import mujoco
    from hl_audit.perturbations import apply_physics_scales

    base = env.unwrapped
    apply_physics_scales(
        base.model,
        env._scratch_data,
        env._snap,
        mass_scale=spec["mass_scale"],
        friction_scale=spec["friction_scale"],
    )
    mujoco.mj_forward(base.model, base.data)


def simulate(name, seed, tape, trace=False):
    noise, delays, physics, switch = tape
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=seed)
    try:
        obs, _ = env.reset(seed=seed)
        act = controller(name)
        last = np.zeros(6)
        total = 0.0
        measurements = {}
        onset = switch["onset"] if switch else 0
        times = {104, onset + 100, onset + 250, 600, 999}
        count = 0
        for t in range(1000):
            if switch and t == onset:
                change(env, switch)
            u = act(obs + noise[t], t)
            if trace:
                p = act.__self__
                count += int(p.active and p.relax)
                if t in times:
                    measurements[str(t)] = [
                        p.mass.mean,
                        p.mass.sd,
                        p.grip.mean,
                        p.grip.running,
                        p.pitch_offset,
                    ]
            obs, reward, done, timeout, _ = env.step(last if delays[t] else u)
            total += float(reward)
            last = u
            if done or timeout:
                break
        if not np.isfinite(total):
            raise ValueError("non-finite return")
        result = {"score": total, "steps": t + 1}
        if trace:
            result.update(measurements=measurements, relaxed=count)
        return result
    finally:
        env.close()


def trial(case):
    tape = disturbance(case)
    return {m: simulate(m, case.seed, tape, m == "walker" and case.trial < 4) for m in METHODS}


def controls(case):
    tape = disturbance(case)
    return {m: simulate(m, case.seed, tape) for m in EXTRA_METHODS}
