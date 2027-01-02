"""Secondary paired check of all archived final Dispatch programs on their original cases."""

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from heurbench.core import evaluate_policy


def replay(path):
    scores = json.loads(path.read_text())["final"]["hidden_test"]
    source = (path.parent / "policies/final.py").read_text()
    rows = []
    for stage in range(3):
        # Allow for concurrent CPU contention on archival verification only.
        result = evaluate_policy("dispatch", stage, "test", source, timeout=240)
        assert not result.error and len(result.cases) == 24, (path, result.error)
        assert result.score == scores[str(stage)]["score"], (path, stage, result.score)
        for case in result.cases:
            assert not case.get("error")
            rows.append((path.parent.name, stage, case["case"], case["score"]))
    print(path.parent.name, file=sys.stderr, flush=True)
    return rows


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["policy", "stage", "case", "score"])
    paths = sorted((Path(sys.argv[1]) / "results").glob("dispatch__*/run.json"))
    assert len(paths) == 15
    with ThreadPoolExecutor(3) as pool:
        for rows in pool.map(replay, paths):
            writer.writerows(rows)
