"""Commit the random key digest, then evaluate without disclosing partial results."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from causes.contest import tournament
from inertia.run import save

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def locked():
    for folder in ("inertia", "estimator", "evidence", "causes"):
        for line in (ROOT.parent / folder / "frozen.sha256").read_text().splitlines():
            digest, name = line.split()
            if sha256((ROOT.parent / name).read_bytes()).hexdigest() != digest:
                raise ValueError("file changed: " + name)


def read_key(path):
    token = path.read_text().strip()
    if sha256(token.encode()).hexdigest() != (ROOT / "seed.sha256").read_text().strip():
        raise ValueError("bad key")
    return int(token, 16)


def run(keyfile, out):
    from causes.world import controls, trial

    key = read_key(keyfile)
    out.mkdir(mode=0o700, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:

        def batch(function, cases):
            for i, row in enumerate(pool.map(function, cases), 1):
                if i % 96 == 0 or i == len(cases):
                    print(function.__name__, i, "of", len(cases), flush=True)
                yield row

        log, _, _ = tournament(key, lambda cases: batch(trial, cases))
        initial = [c for c in log if c.trial == 0]
        diagnostic = list(batch(controls, initial))
    locked()
    for filename, cases, rows in (("search", log, log.values()), ("controls", initial, diagnostic)):
        save(
            out / (filename + ".jsonl"),
            ({"case": asdict(c), "rows": r} for c, r in zip(cases, rows, strict=True)),
        )
    (out / "seed.txt").write_text(keyfile.read_text())
    print("revealed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keyfile", type=Path)
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    if args.folder is None:
        token = secrets.token_hex(16)
        with args.keyfile.open("x") as f:
            args.keyfile.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        locked()
        run(args.keyfile, args.folder)
