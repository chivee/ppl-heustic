"""Run the same six attack objectives and proposals with an independent seed range."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from causes.contest import CONTROLS, disturbance, tournament
from direct.score import insist
from inertia.run import save
from reset.study import check as check_previous

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ABLATIONS = ("no_mass", "no_pulse", "fixed_mix")


def fresh(c):
    return replace(c, panel="rescue", seed=c.seed + 2_500_000_000)


def attack(key, evaluate):
    def visit(cases):
        return evaluate([fresh(c) for c in cases])

    log, paths, best = tournament(key, visit)
    return (
        {fresh(c): r for c, r in log.items()},
        {t: [list(map(fresh, p)) for p in group] for t, group in paths.items()},
        {t: list(map(fresh, cs)) for t, cs in best.items()},
    )


def run_candidate(seed, tape, arm="walker"):
    import numpy as np

    from causes.world import change, make_env, stack_perturbations
    from rescue.policy import Rescue

    noise, delay, physics, switch = tape
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=seed)
    try:
        obs, _ = env.reset(seed=seed)
        act = Rescue().start()
        p = act.__self__
        p.use_mass = arm != "no_mass"
        p.use_pulse = arm != "no_pulse"
        p.use_grip = arm != "fixed_mix"
        total = 0.0
        last = np.zeros(6)
        first = -1
        for t in range(1000):
            if switch and t == switch["onset"]:
                change(env, switch)
            u = act(obs + noise[t], t)
            if first < 0 and (p.blends or p.reductions or (p.use_pulse and p.start_pulse >= 0)):
                first = t
            obs, r, done, tr, _ = env.step(last if delay[t] else u)
            total += float(r)
            last = u
            if done or tr:
                break
        return {
            "steps": t + 1,
            "score": total,
            "blend": p.blends,
            "reduce": p.reductions,
            "grip": p.grip_adjustments,
            "alert": p.start_pulse,
            "peak": p.peak,
            "first": first,
        }
    finally:
        env.close()


def trial(c):
    from causes.world import simulate

    tape = disturbance(c)
    rows = {m: simulate(m, c.seed, tape) for m in CONTROLS}
    rows["walker"] = run_candidate(c.seed, tape)
    return rows


def ablate(c):
    tape = disturbance(c)
    return {m: run_candidate(c.seed, tape, m) for m in ABLATIONS}


def check():
    check_previous()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, name = line.split()
        insist(sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest, name)


def read_key(path):
    token = path.read_text().strip()
    insist(
        sha256(token.encode()).hexdigest() == (ROOT / "seed.sha256").read_text().strip(),
        "invalid key",
    )
    return int(token, 16)


def run(keyfile, out):
    check()
    key = read_key(keyfile)
    out.mkdir(mode=0o700, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:

        def batch(fn, cases):
            for i, r in enumerate(pool.map(fn, cases), 1):
                if i % 96 == 0 or i == len(cases):
                    print(fn.__name__, i, "of", len(cases), flush=True)
                yield r

        log, _, _ = attack(key, lambda cases: batch(trial, cases))
        initial = [c for c in log if c.trial == 0]
        extra = list(batch(ablate, initial))
    check()
    save(out / "search.jsonl", ({"case": asdict(c), "rows": r} for c, r in log.items()))
    save(
        out / "ablation.jsonl",
        ({"case": asdict(c), "rows": r} for c, r in zip(initial, extra, strict=True)),
    )
    (out / "seed.txt").write_text(keyfile.read_text())
    print("revealed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keyfile", type=Path)
    p.add_argument("output", nargs="?", type=Path)
    args = p.parse_args()
    if args.output is None:
        token = secrets.token_hex(16)
        with args.keyfile.open("x") as f:
            args.keyfile.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        run(args.keyfile, args.output)
