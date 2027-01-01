"""One frozen run. No scores are published until all adaptive paths finish."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import secrets

from inertia.contest import contest, switches

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def locked():
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        digest, name = line.split()
        if sha256((ROOT.parent / name).read_bytes()).hexdigest() != digest:
            raise ValueError("file changed: " + name)


def read_key(path):
    token = path.read_text().strip()
    if sha256(token.encode()).hexdigest() != (ROOT / "seed.sha256").read_text().strip():
        raise ValueError("bad key")
    return int(token, 16)


def save(path, data):
    with path.open("x") as out:
        for row in data:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)


def run(keyfile, out):
    from inertia.world import change, previous, trial
    key = read_key(keyfile)
    out.mkdir(mode=0o700, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        def batch(label, function, cases):
            rows = []
            for row in pool.map(function, cases):
                rows.append(row)
                if len(rows) % 96 == 0 or len(rows) == len(cases):
                    print(label, len(rows), flush=True)
            return rows

        def evaluate(cases):
            return batch("search", trial, cases)

        records, _, _ = contest(key, evaluate)
        initial = [c for c in records if c.trial < 4]
        refs = batch("reference", previous, initial)
        conditions = switches(key)
        changes = batch("switch", change, conditions)
    locked()
    save(out / "search.jsonl", (dict(case=asdict(c), rows=r) for c, r in records.items()))
    save(out / "reference.jsonl", (dict(case=asdict(c), previous=r)
                                   for c, r in zip(initial, refs, strict=True)))
    save(out / "changes.jsonl", (dict(setting=s, rows=r)
                                 for s, r in zip(conditions, changes, strict=True)))
    (out / "seed.txt").write_text(keyfile.read_text())
    print("revealed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keyfile", type=Path)
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    locked()
    if args.folder is None:
        token = secrets.token_hex(16)
        with args.keyfile.open("x") as f:
            args.keyfile.chmod(0o600)
            print(token, file=f)
        print(sha256(token.encode()).hexdigest())
    else:
        run(args.keyfile, args.folder)
