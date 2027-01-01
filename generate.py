"""Generate independent site records with the original, unmodified simulator."""
import argparse
import csv
import gzip
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from upstream import HLE, LENGTH, PANEL, STREAMS, WAVE

sys.path.insert(0, str(HLE / "history"))
from run import unit


def site(i):
    table, trace = io.StringIO(), io.StringIO()
    unit(WAVE, i, csv.writer(table), trace)
    # Store the original paired-history scores for independent replay checks.
    rows = [row for row in csv.reader(io.StringIO(table.getvalue()))
            if row[3] == 'paired' and row[5] != '0']
    assert len(rows) == 2 * 10 * 12
    return trace.getvalue(), rows


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    PANEL.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for start in range(0, STREAMS * LENGTH, LENGTH):
            path = PANEL / f"{start // LENGTH:03d}.jsonl.gz"
            if path.exists():
                with gzip.open(path, "rt") as f:
                    ids = [(r['wave'], r['block']) for r in map(json.loads, f)]
                assert ids == [(WAVE, j) for j in range(start, start + LENGTH)]
                continue
            part = path.with_suffix(".partial")
            with gzip.open(part, "wt", compresslevel=2) as f:
                for raw, rows in pool.map(site, range(start, start+LENGTH), chunksize=2):
                    rec = json.loads(raw)
                    rec['scores'] = [[r[2], r[4], int(r[5]), float(r[11]), int(r[15])] for r in rows]
                    f.write(json.dumps(rec, separators=(',', ':')) + '\n')
            part.replace(path)
            print(f"{start + LENGTH}/{STREAMS * LENGTH}", flush=True)


if __name__ == "__main__":
    main()
