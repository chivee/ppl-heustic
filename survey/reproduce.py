"""From repository root: python -m survey.reproduce audit|bandit|heur|walker [cache]."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
with (HERE / "sources.csv").open() as fp:
    SNAP = {r["repo"]: r["sha"] for r in csv.DictReader(fp)}
SMP = "SMPyBandits/SMPyBandits"
SNAP[SMP] = "89723f14fdb084a1b7a4a94cd1ba2996162a3882"
UP = "koriyoshi2041/heuristic-learning-experiments"
HEUR = "Tastick0829/heurbench"
AUDIT = "EZfan/hl-policy-audit"


def fetch(cache, repo, path, digest):
    commit = SNAP[repo]
    if path:
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
        name = Path(path).name
    else:
        url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
        name = repo.split("/")[-1] + "-" + commit + ".tar.gz"
    target = cache / name
    if not target.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(target)], check=True)
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected snapshot at {url}")
    return target


def extract(cache, repo, digest):
    path = fetch(cache, repo, None, digest)
    with tarfile.open(path) as tf:
        tf.extractall(cache, filter="data")
    return path.with_suffix("").with_suffix("")


def audit(cache):
    tasks = json.loads(
        fetch(
            cache,
            "hlbench/hlbench.github.io",
            "hlbench-v1.json",
            "c83416d978672272c7ac7c33a6b122484a73b556cbe19f73202afdde5ab1136f",
        ).read_text()
    )["tasks"]
    assert len(tasks) == 42 and len({t["domain"] for t in tasks}) == 8
    print("HLBench #28", tasks[27]["scopeNote"]["zh"])
    ts = fetch(
        cache,
        "lixus7/HeurTS",
        "results/tailored_programs.json",
        "76ad8ae39eeff3598e428b2bbefa761ce526188e0ee67b064bb621ae8c752fa3",
    )
    recent = json.loads(ts.read_text())["recent_sources"]
    results = recent["by_source_vs_refined_with_almanac"]
    assert len(results) == 54 and recent["metrics"] == ["MASE", "CRPS"]
    print(
        "HeurTS improvements over refined with almanac",
        [sum(v < 0 for v in metric) for metric in zip(*results.values(), strict=True)],
        "both",
        sum(a < 0 and b < 0 for a, b in results.values()),
    )
    path = fetch(
        cache,
        "Trinkle23897/beating-neural-nets",
        "results/mujoco-episodes.csv",
        "ed6767bd36ad9f7327c46ee596be247c338cb412312f8d1b9b8b3bb6fa3c0ed1",
    )
    with path.open() as fp:
        rows = list(csv.DictReader(fp))
    names = sorted({r["task"] for r in rows})
    assert len(names) == 11 and len(rows) == 11 * 256
    for name in names:
        runs = [r for r in rows if r["task"] == name]
        assert len({r["seed"] for r in runs}) == len(runs) == 256
        if name == "InvertedPendulum-v5":
            assert all(float(r["score"]) == 1000 for r in runs)
        if name == "Walker2d-v5":
            with (HERE.parent / "drive/results/nominal.csv").open() as fp:
                for x, y in zip(runs, csv.DictReader(fp), strict=True):
                    assert (x["seed"], x["score"], x["steps"]) == (
                        y["seed"],
                        y["return"],
                        y["steps"],
                    )
        print(name, len(runs), round(fmean(float(r["score"]) for r in runs), 4))
    path = fetch(
        cache,
        UP,
        "extensions/bandits/scores.csv",
        "ebad95af66af04e3005e31f4d8dd88d2600996c5e5b113bb57a81052f41f6f1b",
    )
    with path.open() as fp:
        rows = [r for r in csv.DictReader(fp) if int(r["problem"]) < 6]
    for method in ["W500", "Global", "S160", "A2"]:
        group = [r for r in rows if r["policy"] == method]
        assert len(group) == 768 and {(int(r["problem"]), int(r["seed"])) for r in group} == {
            (i, s) for i in range(6) for s in range(9600, 9728)
        }
        print(method, round(fmean(float(r["regret"]) for r in group), 2))


def compare(name, raw):
    path = RESULTS / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as saved:
        if saved.read() != raw:
            raise ValueError(f"Run differs from {name}")
    print("matched", name)


def check_runner(binary):
    """A deterministic arm switch makes pseudo-regret exactly count missed rewards."""
    cases = ["2 2\n0 1 0\n10000 0 1\n", "2 2\n0 1 1\n10000 1 1\n"] * 3
    rows = list(
        csv.DictReader(
            subprocess.check_output(
                [binary, "11", "1", "0"], input="".join(cases), text=True
            ).splitlines()
        )
    )
    assert len(rows) == 42
    for row in rows:
        assert float(row["regret"]) + int(row["reward"]) == 20000
        if int(row["problem"]) % 2:
            assert int(row["reward"]) == 20000


def bandit(cache):
    config = fetch(
        cache,
        SMP,
        "SMPyBandits/configuration_nonstationary.py",
        "bd086cd9a362818bd540ea954630102dd4aba6a71ad5a1aef420045286383cc5",
    )
    fetch(
        cache,
        UP,
        "extensions/bandits/policies.hpp",
        "f55c0c1452cc1bf91c2259d75d98c98ae19d40a003b132e4a693254874c06008",
    )
    schedule = subprocess.check_output([sys.executable, HERE / "bandit/stream.py", config])
    binary = cache / "bandit_runner"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-iquote",
            cache,
            HERE / "bandit/run.cpp",
            "-o",
            binary,
        ],
        check=True,
    )
    check_runner(binary)
    for name, args in json.loads((HERE / "seeds.json").read_text()).items():
        raw = subprocess.check_output([binary, *map(str, args)], input=schedule)
        compare(name + ".csv.gz", raw)


def run(module, root, *args):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(map(str, [root, HERE.parent, HERE.parent / "review"])),
    )
    return subprocess.check_output(
        [sys.executable, "-m", "survey." + module, *args], cwd=HERE.parent, env=env
    )


def heur(cache):
    root = extract(cache, HEUR, "c819b7f4001a11b41d953afe8b3af258639914fe1bb667ee373e66490e26c330")
    compare("heur.csv", run("heur.run", root, root))
    compare("dispatch_replay.csv", run("heur.replay", root, root))


def walker(cache):
    root = extract(cache, AUDIT, "a090e8412541624633d88189ab7f110a2e533c2ccb36608b09bf56871ed27363")
    compare("walker.csv", run("walker", root / "src"))


if __name__ == "__main__":
    tasks = {"audit": audit, "bandit": bandit, "heur": heur, "walker": walker}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tasks)
    parser.add_argument("cache", type=Path, nargs="?", default=Path(".lab/survey"))
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    tasks[args.task](args.cache.resolve())
