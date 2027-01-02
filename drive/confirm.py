"""Independent confirmation against thresholds fitted to historical episodes."""

import json
import secrets
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from direct.score import insist
from drive.calibration import cutoff, equivalent
from drive.contest import RESULTS, ROOT, cases, check, episode, tape
from drive.policy import Drive, choose
from drive.score import MODELS, bootstrap

PRIMARY = ("impulse", "hybrid")
METHODS = (*PRIMARY, "short", "original", "retuned_recent")
DEV = list(map(json.loads, (ROOT / "development/probabilities.jsonl").read_text().splitlines()))
CUTS = {k: cutoff(DEV, k)["cut"] for k in MODELS}
BOUND = equivalent()


def schedule(key):
    # Fresh random streams. Make all four seed ranges disjoint.
    for j in range(2):
        for c in cases(key + j):
            yield {**c, "seed": c["seed"] + (j + 1) * 1_000_000_000, "rep": j}


def verify(path):
    check()
    for line in (ROOT / "confirm.sha256").read_text().splitlines():
        digest, name = line.split()
        insist(sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest, name)
    token = path.read_text().strip()
    insist(
        sha256(token.encode()).hexdigest() == (ROOT / "confirm-seed.sha256").read_text().strip(),
        "key",
    )
    return int(token, 16)


def choices(estimates):
    if estimates is None:
        return {k: None for k in ("recent", *METHODS)}
    return {
        "recent": choose(estimates["recent"][1]),
        **{k: "fast" if estimates[k][1] > CUTS[k] else "safe" for k in (*PRIMARY, "short")},
        "original": choose(estimates["impulse"][1]),
        "retuned_recent": "fast" if estimates["recent"][1] > CUTS["recent"] else "safe",
    }


class Alternative(Drive):
    def apply(self, choice):
        self.selected = "safe" if choice == "fast" else "fast"
        super().apply(self.selected)


class Reference(Drive):
    def apply(self, choice):
        as_point = "fast" if self.reading < BOUND else "safe"
        insist(as_point == choice, "point rule")
        super().apply(choice)


def play(c):
    dist = tape(c)
    v = episode(Reference(), c["seed"], dist)
    actions = choices(v["estimates"])
    insist(v["selected"] == actions["recent"], "choice")
    scores = {v["selected"] or "unchanged": [v["score"], v["steps"]]}
    if len(set(actions.values())) > 1:
        y = episode(Alternative(), c["seed"], dist)
        insist(v["estimates"] == y["estimates"] and y["selected"] != v["selected"], "prefix")
        scores[y["selected"]] = [y["score"], y["steps"]]
    return {"case": c, "estimates": v["estimates"], "scores": scores}


def summarize(rows):
    selected = [choices(r["estimates"]) for r in rows]
    eligible = np.array([r["estimates"] is not None for r in rows])
    true = np.array([r["case"]["mass"] for r in rows])
    y = {}
    out = {}
    for name in ("recent", *METHODS):
        outcomes = np.array(
            [r["scores"][pick[name] or "unchanged"] for r, pick in zip(rows, selected, strict=True)]
        )
        y[name] = outcomes[:, 0]
        d = y["recent"] - y[name]
        out[name] = {
            "mean": float(y[name].mean()),
            "gap": float(d.mean()),
            "full": int((outcomes[:, 1] == 1000).sum()),
            "wins": int((d > 0).sum()),
            "losses": int((d < 0).sum()),
            "mass_errors": sum(
                int((a[name] == "fast") != (m < 0.96))
                for a, m in zip(selected, true, strict=True)
                if a[name]
            ),
        }
    err = {}
    for name in MODELS:
        m, p = np.array([r["estimates"][name] for r in rows if r["estimates"]]).T
        err[name] = [
            float(np.abs(m - true[eligible]).mean()),
            float(np.mean(((true[eligible] < 0.96) - p) ** 2)),
        ]
    z = np.zeros((len(rows), 2))
    b = bootstrap(np.column_stack((z, *(y["recent"] - y[k] for k in METHODS))), eligible)
    for j, name in enumerate(METHODS):
        out[name]["ci95"] = np.quantile(b[:, 2 + j], [0.025, 0.975]).tolist()
        if name in PRIMARY:
            out[name]["joint"] = np.quantile(b[:, 2 + j], [0.0125, 0.9875]).tolist()
    return {"n": len(rows), "eligible": int(eligible.sum()), "measurements": err, "control": out}


def report(rows, key):
    for c, r in zip(schedule(key), rows, strict=True):
        insist(c == r["case"], "schedule")
        arms = {x or "unchanged" for x in choices(r["estimates"]).values()}
        insist(set(r["scores"]) == arms, "incomplete")
        insist(
            all(np.isfinite(y[0]) and 1 <= y[1] <= 1000 for y in r["scores"].values()), "invalid"
        )
    out = {"cuts": CUTS, "pooled": summarize(rows)}
    for p, label in enumerate(("C", "D")):
        out[label] = summarize([r for r in rows if r["case"]["panel"] == p])
    out["pass"] = all(out["pooled"]["control"][k]["joint"][0] > 0 for k in PRIMARY)
    out["both_positive"] = all(out[g]["control"][k]["gap"] > 0 for g in ("C", "D") for k in PRIMARY)
    return out


def run(path, dest):
    key = verify(path)
    dest.mkdir(mode=0o700, exist_ok=False)
    jobs = list(schedule(key))
    with ProcessPoolExecutor(4) as pool, (dest / "confirm.jsonl").open("x") as f:
        for i, r in enumerate(pool.map(play, jobs), 1):
            print(json.dumps(r, allow_nan=False, separators=(",", ":")), file=f)
            if i % 128 == 0:
                print(i, len(jobs), flush=True)
    verify(path)
    (dest / "confirm-seed.txt").write_bytes(path.read_bytes())
    print("revealed")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        key = verify(RESULTS / "confirm-seed.txt")
        rows = list(map(json.loads, (RESULTS / "confirm.jsonl").read_text().splitlines()))
        print(json.dumps(report(rows, key), allow_nan=False, indent=2))
    elif len(sys.argv) == 2:
        token = secrets.token_hex(16)
        with Path(sys.argv[1]).open("x") as f:
            f.write(token + "\n")
        print(sha256(token.encode()).hexdigest())
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]))
