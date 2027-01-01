"""Offline gain search. Reproduce centers or just validate the two frozen presets."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from direct.settings import DELAY, NOISY, feedback

HERE = Path(__file__).parent
JOBS = {"delay": (222, 60, 41), "mixed": (432, 55, 30)}
SCALES = np.array([.14, .20, .18, .22, .22, .22, .055, .055, .055, .055, .055,
                   .005, .009, .12, .017, .017, .025, .046, .046, .046, .040, .04, .04])


def initial(job):
    p = np.array([.50, -.1, .15, .45, -.26, .48, .77, .85, .72, .75, .79, -.003,
                  .014, .04, 0, 0, 0, 1, 1, 1, 0, 0, 0])
    if job == "mixed":
        p[0], p[12] = .36, .002
    return p


def schedule(job, evaluate, rounds):
    seed, _, _ = JOBS[job]
    rng = np.random.default_rng(seed)
    n = len(SCALES)
    base = initial(job)
    covariance = np.eye(n)
    center, path = np.zeros(n), np.zeros(n)
    weights = np.log(np.arange(1, 5)/4.5)
    weights /= weights.sum()
    step = .75
    for k in range(rounds):
        z = rng.multivariate_normal(np.zeros(n), covariance, size=12)
        z[0] = 0
        candidates = base + (center + step*z)*SCALES
        stats = evaluate(job, seed*1000+k, candidates)
        score, steps = stats[:, :, 0], stats[:, :, 1]
        objective = (.55*score.mean(1) + .45*np.sort(score, axis=1)[:, :2].mean(1)
                     + .00045*np.minimum(steps, 990).mean(1)*1000)
        elite = z[np.argsort(-objective)[:4]]
        move = weights @ elite
        center += .75*step*move
        path = .72*path + np.sqrt(1-.72**2)*move/np.linalg.norm(weights)
        covariance = (.96*covariance + .012*np.outer(path, path)
                      + .028*((weights*elite.T) @ elite))
        step = max(.36, step*.991)
        yield candidates[0]


def panel(env, job, seed):
    from blind.challenge import Case
    from response import study
    from robust import challenge
    rng = np.random.default_rng(seed)
    families = (("latency", "permanent", "intermittent", "blocks") if job == "delay"
                else ("lag_bias", "offset", "drift_lag", "glitches", "traction"))
    tapes = []
    for f in families:
        n = 6 if f in challenge.FAMILIES else 3
        c = Case("dev", f, "full", 0, 0, int(rng.integers(90000, 30000000)), tuple(rng.random(n)))
        if n == 6:
            noise, delayed, physics = challenge.perturb(c)
        else:
            noise, delayed, physics = np.zeros((1000, 17)), study.tape(c), {}
        # The simulator uses the Gymnasium reset state. Player.act receives
        # only public sensor readings, step and the fixed development gains.
        env.reset(seed=c.seed)
        state = env.unwrapped.data
        tapes.append(np.r_[physics.get("friction_scale", 1.), physics.get("mass_scale", 1.),
                           state.qpos, state.qvel, np.c_[noise, delayed].ravel()])
    return tapes


def build(temp, env):
    import mujoco
    root = Path(mujoco.__file__).parent
    path = Path(temp)/"simulator.so"
    subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fopenmp", "-shared", "-fPIC",
                    "-I"+str(root/"include"), str(HERE/"simulator.cc"),
                    str(root/"libmujoco.so.3.6.0"), "-Wl,-rpath,"+str(root), "-o", str(path)],
                   check=True)
    lib = ct.CDLL(str(path))
    lib.init.argtypes = [ct.c_char_p]
    if not lib.init(env.unwrapped.fullpath.encode()):
        raise RuntimeError("Walker2d model load failed")
    ptr = ct.c_void_p
    lib.run.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr, ct.c_int, ct.c_int]
    lib.run.restype = None

    def evaluate(job, seed, params):
        cases = panel(env, job, seed)
        batch = np.repeat(params, len(cases), axis=0).astype(float)
        pointers = np.tile([x.ctypes.data for x in cases], len(params)).astype(np.uintp)
        out = np.empty((len(pointers), 2))
        lib.run(len(out), batch.shape[1], batch.ctypes.data, pointers.ctypes.data,
                out.ctypes.data, 4, 1000)
        return out.reshape(len(params), len(cases), 2)
    return evaluate


def check_presets(data):
    for job, expected in (("delay", DELAY), ("mixed", NOISY)):
        p = np.array(data[job][JOBS[job][2]]).round(5)
        values = (p[1:6]+p[0], p[6:11], p[[11, 12, 14, 15, 16]], p[13], p[17:20], p[20:23])
        preset = feedback(*(x.round(5).tolist() for x in values))
        for got, ref in zip(preset, expected, strict=True):
            np.testing.assert_array_equal(got, ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=0)
    rounds = parser.parse_args().rounds
    data = json.loads((HERE/"centers.json").read_text())
    check_presets(data)
    print("Static presets verified")
    if rounds:
        import gymnasium as gym
        with tempfile.TemporaryDirectory() as temp, gym.make("Walker2d-v5") as env:
            evaluate = build(temp, env)
            for name, (_, count, _) in JOBS.items():
                for k, row in enumerate(schedule(name, evaluate, min(rounds, count))):
                    np.testing.assert_allclose(row, data[name][k], rtol=0., atol=1e-10)
                print(name, min(count, rounds), "centers verified")
