"""Repeat the neutral driver on the 480 earlier, now development-only, conditions."""

from concurrent.futures import ProcessPoolExecutor
import json

from estimator.score import load
from estimator.study import setup
from evidence.study import FAMILIES, rollout


def replay(record):
    spec = record["spec"]
    ref = rollout(spec, setup(spec), "reference")
    old = record["rows"]["reference"]
    if (ref["score"], ref["steps"]) != (old["score"], old["steps"]):
        raise ValueError("reference driver changed")
    for k, v in old["measurements"].items():
        if any(ref["measurements"][k][m] != v[m] for m in ("adaptive", "median5")):
            raise ValueError("observer inputs changed")
    return record | {"rows": {"reference": ref}}


def errors(records):
    out = {}
    for family in (*FAMILIES, "all"):
        rows = [r for r in records if family == "all" or r["spec"]["family"] == family]
        observations = [
            (r["mass"], r["rows"]["reference"]["measurements"]["100"])
            for r in rows
            if "100" in r["rows"]["reference"]["measurements"]
        ]
        out[family] = dict(
            n=len(observations),
            mae={
                m: sum(abs(y - v[m]) for y, v in observations) / len(observations)
                for m in ("quick", "adaptive", "median5")
            },
        )
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        records = list(pool.map(replay, load()))
    print(json.dumps(errors(records), indent=2, allow_nan=False))
