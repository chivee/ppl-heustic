"""Compare final programs on the public v0.1 test split. No LLM harness."""

import csv
import json
import sys
from pathlib import Path

from heurbench.baselines import REFERENCE_SOURCES
from heurbench.core import evaluate_policy

HERE = Path(__file__).resolve().parent


def run(root):
    for task, n in [("cartpole", 64), ("grid", 64), ("dispatch", 24)]:
        files = sorted((root / "results").glob(f"{task}__*/run.json"))
        assert len(files) == 15
        for path in files:
            scores = json.loads(path.read_text())["final"]["hidden_test"]
            for stage in range(3):
                published = scores[str(stage)]
                assert not published["error"] and not published["case_error_count"]
                yield task, stage, path.parent.name, "mean", published["score"]
        if task == "dispatch":
            source = (HERE / "dispatch.py").read_text()
            assert source.count("draws = 16") == 1
            methods = {"forecast": source, "greedy": source.replace("draws = 16", "draws = 0")}
        else:
            methods = {"reference": REFERENCE_SOURCES[task]}
        for name, source in methods.items():
            for stage in range(3):
                result = evaluate_policy(task, stage, "test", source)
                if result.error or len(result.cases) != n:
                    raise ValueError((task, stage, result.error, len(result.cases)))
                print(task, stage, name, result.score, result.seconds, file=sys.stderr, flush=True)
                for row in result.cases:
                    assert not row.get("error"), row
                    yield task, stage, name, row["case"], row["score"]
                yield task, stage, name, "mean", result.score


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "stage", "policy", "case", "score"])
    writer.writerows(run(Path(sys.argv[1])))
