"""Matched 2 x 2 x 2 stress test, independent of the six-objective search."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from causes.contest import CONTROLS
from direct.score import insist
from inertia.run import save
from stride.contest import check as previous

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ARMS = ("stay", "shorter", "faster", "adaptive")
SIZE = 32


def cases(key):
    rng = np.random.default_rng([key, 3387])
    seeds = rng.choice(500_000_000, SIZE, replace=False)
    for i, seed in enumerate(seeds):
        a, b, c, d, e, f = rng.random(6)
        direction = -1 if i < SIZE // 2 else 1
        bias = (0.03 + 0.055 * abs(2 * f - 1)) * (1 if f >= 0.5 else -1)
        for code in range(8):
            yield {
                "seed": 12_000_000_000 + int(seed),
                "code": code,
                "sign": direction,
                "onset": 200 + int(120 * a),
                "mass": 0.92 - 0.10 * b if code & 1 else 1.0,
                "friction": 1 + direction * (0.12 + 0.20 * c) if code & 2 else 1.0,
                "sigma": 0.0005 + 0.006 * d,
                "start": 285 + int(95 * e),
                "bias": bias if code & 4 else 0.0,
            }


def tape(c):
    noise = np.random.default_rng([c["seed"], 3511]).normal(size=(1000, 17)) * c["sigma"]
    noise[c["start"] : c["start"] + 160, :2] += c["bias"] * np.array([-0.06 / 0.085, 1.0])
    switch = None
    if c["code"] & 3:
        switch = {"onset": c["onset"], "mass_scale": c["mass"], "friction_scale": c["friction"]}
    return noise, np.zeros(1000, dtype=bool), {}, switch


def trial(c):
    from causes import world
    from sole.policy import Sole

    data = tape(c)
    rows = {m: world.simulate(m, c["seed"], data) for m in CONTROLS}
    for mode in ARMS:
        act = Sole().start()
        p = act.__self__
        p.mode = mode
        with patch.object(world, "controller", return_value=act):
            rows[mode] = world.simulate("sole", c["seed"], data)
        if mode == "stay":
            probe = p.probe
        insist(p.probe == probe, "different pre-decision measurements")
    insist(rows[p.choice] == rows["adaptive"], "branch mismatch")
    return {"case": c, "rows": rows, "probe": probe, "choice": p.choice}


def check():
    previous()
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, name = line.split()
        insist(sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest, name)


def keyfile(path):
    check()
    word = path.read_text().strip()
    insist(
        sha256(word.encode()).hexdigest() == (ROOT / "seed.sha256").read_text().strip(), "wrong key"
    )
    return int(word, 16)


def run(path, folder):
    jobs = list(cases(keyfile(path)))
    folder.mkdir(mode=0o700, exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        out = []
        for row in pool.map(trial, jobs):
            out.append(row)
            if len(out) % 16 == 0:
                print(len(out), "of", len(jobs), flush=True)
    check()
    save(folder / "trials.jsonl", out)
    (folder / "seed.txt").write_text(path.read_text())
    print("revealed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", type=Path)
    p.add_argument("folder", nargs="?", type=Path)
    args = p.parse_args()
    if args.folder is None:
        token = secrets.token_hex(16)
        with args.key.open("x") as stream:
            args.key.chmod(0o600)
            print(token, file=stream)
        print(sha256(token.encode()).hexdigest())
    else:
        run(args.key, args.folder)
