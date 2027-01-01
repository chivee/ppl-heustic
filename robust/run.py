"""Commit a seed digest, then run the tournament and disclose all outcomes together."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import secrets
from hashlib import sha256
from robust.challenge import SEARCH, TEST, perturb, tournament

ROOT = Path(__file__).resolve().parents[1]


def check_files():
    for line in (ROOT / "robust/frozen.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"file changed: {path}")


def check_key(token):
    if sha256(token.encode()).hexdigest() != (ROOT / "robust/key.sha256").read_text().strip():
        raise ValueError("unexpected seed")
    return int(token, 16)


def simulate(case):
    from robust.episode import play
    tape = perturb(case)
    names = SEARCH if case.panel == "search" else TEST
    return {m: play(m, case.seed, *tape) for m in names}


def run(token, folder, workers):
    key = check_key(token)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    records = []
    with ProcessPoolExecutor(workers) as pool:
        def evaluate(cases):
            rows = []
            for i, (case, result) in enumerate(zip(cases, pool.map(simulate, cases), strict=True), 1):
                records.append(dict(case=asdict(case), rows=result))
                rows.append(result)
                if i % 48 == 0 or i == len(cases):
                    print(case.panel, len(records), "completed", flush=True)
            return rows
        tournament(key, evaluate)
    check_files()
    with (folder / "episodes.jsonl").open("x") as f:
        for record in records:
            print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f)
    (folder / "key.txt").write_text(token + "\n")
    print("revealed", len(records), "paired trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    check_files()
    if args.out is None:
        token = secrets.token_hex(16)
        with args.key.open("x") as f:
            args.key.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        run(args.key.read_text().strip(), args.out, args.workers)
