"""Independently seeded six-target search. The actor never sees the tape or score."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from causes.contest import CONTROLS, disturbance, tournament
from crosscheck.contest import check as check_previous
from direct.score import insist
from inertia.run import save

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ARMS = {
    "no_route": "use_route",
    "no_guard": "accept",
    "no_step": "allow_step",
    "no_fit": "check_fit",
    "no_support": "check_support",
    "no_timing": "check_timing",
    "no_motion": "check_motion",
    "no_ground": "check_ground",
    "no_height": "require_height",
    "no_projection": "use_projection",
    "no_value": "use_value",
    "no_speed": "speed_up",
    "short": "track_mass",
    "no_grip": "use_contact",
    "unchanged": "use_adjustment",
}


def fresh(c):
    return replace(c, panel="plateau", seed=c.seed + 7_500_000_000)


def attack(key, evaluate):
    log, paths, best = tournament(key, lambda jobs: evaluate([fresh(c) for c in jobs]))
    return (
        {fresh(c): r for c, r in log.items()},
        {t: [list(map(fresh, path)) for path in group] for t, group in paths.items()},
        {t: list(map(fresh, group)) for t, group in best.items()},
    )


def run_candidate(seed, tape, arm="walker", trace=False):
    import numpy as np

    from causes.world import change, make_env, stack_perturbations
    from plateau.policy import Plateau
    from pressure.model import Impact

    noise, delay, physics, switch = tape
    onset = switch["onset"] if switch else 0
    watch = {104, onset + 100, onset + 250, 600, 999}
    env = stack_perturbations(make_env("Walker2d-v5"), physics, rng_seed=seed)
    try:
        obs, _ = env.reset(seed=seed)
        act = Plateau().start()
        a = act.__self__
        if arm != "walker":
            setattr(a, ARMS[arm], False)
        probe = Impact()
        readings = {}
        evidence = {}
        total = 0.0
        last = np.zeros(6)
        for t in range(1000):
            if switch and t == onset:
                change(env, switch)
            o = obs + noise[t]
            u = act(o, t)
            if trace:
                # This running friction estimate is a diagnostic only.
                probe.update(o, t)
                if t in watch:
                    evidence[str(t)] = [float(a.shift), float(a.pitch)]
                    v = a.mass.pdf
                    readings[str(t)] = [
                        float(x)
                        for x in (
                            a.mass.mean,
                            v.mean,
                            v.sd,
                            a.ground.mean,
                            probe.mean,
                            a.pitch_offset,
                            a.tilt.bias,
                            a.mass.lag_chance,
                            a.noise,
                            a.position[0],
                            a.engine.error if a.engine is not None else -1.0,
                        )
                    ]
            obs, reward, done, tr, _ = env.step(last if delay[t] else u)
            total += float(reward)
            last = u
            if done or tr:
                break
        row = {
            "score": total,
            "steps": t + 1,
            "trip": a.trip,
            "fit": a.fit,
            "support": a.support,
            "opening": list(a.opening) if a.opening is not None else None,
            "corrected": a.corrected,
            "projected": a.projected,
            "opportunity": a.opportunity,
            "evidence": a.evidence,
            "choice": a.choice,
            "posterior": a.using_pdf,
            "events": [list(e) for e in a.guard.events],
            "declined": a.guard.declined,
            "contact": list(a.belief) if a.belief is not None else None,
        }
        if trace:
            row["observations"] = readings
            row["applied"] = evidence
        return row
    finally:
        env.close()


def trial(c):
    from causes.world import simulate

    tape = disturbance(c)
    rows = {m: simulate(m, c.seed, tape) for m in CONTROLS}
    rows["walker"] = run_candidate(c.seed, tape, trace=c.trial < 4)
    return rows


def ablate(c):
    tape = disturbance(c)
    return {name: run_candidate(c.seed, tape, name) for name in ARMS}


def check():
    check_previous()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, name = line.split()
        insist(sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest, name)


def read_key(path):
    token = path.read_text().strip()
    insist(
        sha256(token.encode()).hexdigest() == (ROOT / "seed.sha256").read_text().strip(),
        "wrong key",
    )
    return int(token, 16)


def run(keyfile, out):
    check()
    key = read_key(keyfile)
    out.mkdir(mode=0o700, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:

        def batch(fn, jobs):
            for i, r in enumerate(pool.map(fn, jobs), 1):
                if i % 96 == 0 or i == len(jobs):
                    print(fn.__name__, i, "of", len(jobs), flush=True)
                yield r

        log, _, _ = attack(key, lambda jobs: batch(trial, jobs))
        cases = [c for c in log if c.trial == 0]
        extra = list(batch(ablate, cases))
    check()
    save(out / "search.jsonl", ({"case": asdict(c), "rows": r} for c, r in log.items()))
    save(
        out / "ablation.jsonl",
        ({"case": asdict(c), "rows": r} for c, r in zip(cases, extra, strict=True)),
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
