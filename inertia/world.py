"""Evaluator-side rollouts. The agent never receives the simulator or treatment."""
import numpy as np

from blind.sim import make_env, player, stack_perturbations
from direct.attack import tape
from direct.policy import Walker
from inertia.contest import METHODS
from inertia.policy import Adaptive


class FixedMass(Adaptive):
    """Leave both detectors and pose feedback alone. Disable mass decisions."""
    def compensate(self):
        pass


def simulate(method, seed, disturbance, switch=None, trace=False):
    noise, delays, physics = disturbance
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=seed)
    try:
        obs, _ = env.reset(seed=seed)
        if method in ("raw", "threshold"):
            act, _ = player(method)
        else:
            cls = {"adaptive": Adaptive, "fixed": FixedMass, "previous": Walker}[method]
            act = cls().start()
        last = np.zeros(6)
        total = 0.
        history = {}
        onset = switch["onset"] if switch else 0
        checkpoints = {onset+t for t in (-1, 10, 50, 100, 200, 400)}
        for t in range(1000):
            if switch and t == onset:
                # Recompute constants on a scratch buffer, never reset the walker.
                import mujoco
                from hl_audit.perturbations import apply_physics_scales
                base = env.unwrapped
                apply_physics_scales(base.model, env._scratch_data, env._snap,
                                     friction_scale=1., mass_scale=switch["mass"])
                mujoco.mj_forward(base.model, base.data)
            command = act(obs + noise[t], t)
            if trace and t in checkpoints:
                mass = act.__self__.mass
                history[str(t-onset)] = [float(mass.mean), mass.sd, mass.n]
            obs, reward, done, timeout, _ = env.step(last if delays[t] else command)
            total += float(reward)
            last = command
            if done or timeout:
                break
        if not np.isfinite(total):
            raise ValueError("nonfinite score")
        result = {"score": total, "steps": t+1}
        if trace:
            mass = act.__self__.mass
            history["last"] = [float(mass.mean), mass.sd, mass.n]
            result["estimates"] = history
        return result
    finally:
        env.close()


def trial(case):
    disturbance = tape(case)
    measured = case.family == "traction" and case.trial < 4
    methods = (*METHODS, "fixed") if measured else METHODS
    return {m: simulate(m, case.seed, disturbance, trace=(measured and m == "adaptive"))
            for m in methods}


def change(spec):
    noise = np.random.default_rng([spec["seed"], 29]).normal(size=(1000, 17))*spec["sigma"]
    setting = noise, np.zeros(1000, dtype=bool), {}
    return {m: simulate(m, spec["seed"], setting, switch=spec, trace=m == "adaptive")
            for m in (*METHODS, "fixed")}


def previous(case):
    return simulate("previous", case.seed, tape(case))
