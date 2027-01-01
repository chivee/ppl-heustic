"""Commit the hidden key first. Reveal it and the records only after both panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import secrets

from blind.challenge import design, search, holdout

ROOT = Path(__file__).resolve().parents[1]


def digest(key):
    return sha256(key.encode("ascii")).hexdigest()


def check_files():
    for line in (ROOT / "blind/frozen.sha256").read_text().splitlines():
        expected, name = line.split()
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("unexpected change in " + name)


def run(token, outdir, workers):
    check_files()
    if digest(token) != (ROOT / "blind/key.sha256").read_text().strip():
        raise ValueError("key does not match public commitment")
    from blind.sim import simulate
    outdir.mkdir(mode=0o700, parents=True, exist_ok=False)
    key = int(token, 16)
    random, bases, repeats = design(key)
    records = []
    with ProcessPoolExecutor(workers) as pool:
        def evaluate(cases):
            results = []
            for i, (case, rows) in enumerate(zip(cases, pool.map(simulate, cases), strict=True), 1):
                records.append(dict(case=asdict(case), rows=rows))
                results.append(rows)
                if i % 60 == 0 or i == len(cases):
                    print(case.panel, i, "/", len(cases), flush=True)
            return results

        winners = search(key, bases, evaluate)
        evaluate(holdout(winners, repeats))
        evaluate(random)
    check_files()
    with (outdir / "episodes.jsonl").open("x") as f:
        for record in records:
            print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f)
    (outdir / "key.txt").write_text(token+"\n")
    print("Revealed", len(records), "paired cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", type=Path)
    parser.add_argument("outdir", nargs="?", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.outdir is None:
        check_files()
        secret = secrets.token_hex(16)
        with args.key.open("x") as stream:
            args.key.chmod(0o600)
            print(secret, file=stream)
        print(digest(secret))
    else:
        run(args.key.read_text().strip(), args.outdir, args.workers)
