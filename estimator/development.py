"""Ten known cases, never used in the fresh paired comparison."""

from concurrent.futures import ProcessPoolExecutor
import json

from estimator.study import ROOT, run

OLDER = ROOT.parent / "inertia" / "results"


def known():
    with (OLDER / "six.jsonl").open() as f:
        for line in f:
            item = json.loads(line)
            yield "six", item["case"], item["rows"]["adaptive"]
    with (OLDER / "failures.jsonl").open() as f:
        indices = {json.loads(line)["line"] for line in f}
    with (OLDER / "search.jsonl").open() as f:
        for i, line in enumerate(f, 1):
            if i in indices:
                item = json.loads(line)
                yield "four", item["case"], item["rows"]["adaptive"]


if __name__ == "__main__":
    cases = list(known())
    with ProcessPoolExecutor(2) as pool:
        for (origin, c, old), record in zip(
            cases, pool.map(run, [c for _, c, _ in cases]), strict=True
        ):
            if any(old[k] != v for k, v in record["rows"]["adaptive"].items()):
                raise ValueError("original episode changed")
            print(json.dumps(dict(origin=origin, **record), separators=(",", ":"), allow_nan=False))
