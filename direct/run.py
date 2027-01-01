"""One pass. Keep the original seed, noise, delay tape AND score for each winner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import secrets

from direct.attack import METHODS, tape, tournament

ROOT = Path(__file__).resolve().parent


def locked():
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        expected, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"file mismatch: {path}")


def seed(path):
    token = path.read_text().strip()
    if sha256(token.encode()).hexdigest() != (ROOT / "seed.sha256").read_text().strip():
        raise ValueError("unexpected random seed")
    return int(token, 16)


def trial(c):
    from direct.rollout import simulate
    perturbations = tape(c)
    return {m: simulate(m, c.seed, perturbations) for m in METHODS}


def reference(c):
    from direct.rollout import simulate
    return simulate("v041", c.seed, tape(c))


def run(path, folder):
    key = seed(path)
    folder.mkdir(mode=0o700, exist_ok=False)
    records = []
    with ProcessPoolExecutor(4) as pool:
        def evaluate(cases):
            batch = []
            for c, outcome in zip(cases, pool.map(trial, cases), strict=True):
                batch.append(outcome)
                records.append({"case": asdict(c), "rows": outcome})
                if len(records) % 72 == 0:
                    print("search", len(records), flush=True)
            return batch

        selected = tournament(key, evaluate)
        # v0.4.1 never affects selection. Do not rerun the candidate or its opponents.
        old = []
        for c, value in zip(selected, pool.map(reference, selected), strict=True):
            old.append({"case": asdict(c), "v041": value})
            if len(old) % 72 == 0:
                print("previous policy", len(old), flush=True)
    locked()
    for filename, rows in [("search.jsonl", records), ("previous.jsonl", old)]:
        with (folder / filename).open("x") as f:
            for row in rows:
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
    (folder / "seed.txt").write_text(path.read_text())
    print("revealed", len(selected), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    args = ap.parse_args()
    locked()
    if args.out is None:
        token = secrets.token_hex(16)
        with args.path.open("x") as f:
            args.path.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        run(args.path, args.out)
