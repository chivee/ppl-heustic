"""Regenerate public-sensor histories and replay their first alarm, offline only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np

from blind.challenge import Case
from rescue.development.density import frames
from rescue.development.streams import capture, cases, training
from stride.regression import known

ROOT = Path(__file__).resolve().parents[2]


def search(folder):
    with (ROOT / folder / "results/search.jsonl").open() as f:
        yield from map(json.loads, f)


def archive():
    for c in known():
        yield c, None
    with (ROOT / "stride/results/failures.jsonl").open() as f:
        stride = [r["line"] for r in map(json.loads, f)]
    guard = json.loads((ROOT / "loadguard/results/diagnostic.json").read_text())["reranked_lines"]
    for name, lines in [("stride", stride), ("loadguard", guard)]:
        log = list(search(name))
        for num in lines:
            row = log[num - 1]
            yield Case(**row["case"]), row["rows"]["median5"]


def failures():
    # Retain the shortest episode by seed, taking the earliest proposal in a tie.
    for name in ("rescue", "stride", "loadguard", "causes"):
        table = {}
        for row in search(name):
            c = Case(**row["case"])
            result = row["rows"]["median5"]
            if result["steps"] >= 980:
                continue
            if c.seed not in table or result["steps"] < table[c.seed][1]["steps"]:
                table[c.seed] = (c, result)
        yield from table.values()


def corpus():
    return chain(archive(), training(), cases(), failures())


def videos(path):
    with np.load(path / "old.npz") as old:
        yield from old.values()
    for label in ("train", "check", "bad"):
        yield from frames(path, label)


def fit_mask(i):
    return 92 <= i < 956 or 1430 <= i < 1840


def collect(path):
    path.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(capture, archive()))
        bad = list(failures())
        if (len(data), len(bad)) != (92, 728):
            raise ValueError("history sizes")
        np.savez(path / "old.npz", *data)
        for j in range(0, len(bad), 48):
            x = list(pool.map(capture, bad[j : j + 48]))
            np.savez(path / f"bad-{j:03d}.npz", *x)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    collect(p.parse_args().directory)
