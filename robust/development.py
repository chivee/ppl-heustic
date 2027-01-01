"""Old problem instances and controls. Never used as held-out evidence."""
from concurrent.futures import ProcessPoolExecutor
import csv
import sys
import numpy as np
from blind.challenge import perturb, rank
from blind.score import ROOT, verify
from robust.episode import play


def case_results(job):
    c, old = job
    noise, delay, physics = perturb(c)
    bad = rank(old, "release")[0]
    for_name = ("raw", "threshold", "release")
    results = [("original", k, old[k]) for k in for_name]
    for method in (("full", "no_anchor", "no_lead") if bad else ("full",)):
        results.append(("original", method, play(method, c.seed, noise, delay, physics)))
    if bad and c.family == "lag_bias":
        for label, n, d in (("sensors", noise, np.zeros_like(delay)),
                            ("delay", np.zeros_like(noise), delay),
                            ("clean", np.zeros_like(noise), np.zeros_like(delay))):
            for name in ("release", "full"):
                results.append((label, name, play(name, c.seed, n, d, physics)))
    return [(c.family, c.seed, int(bad), label, name, record["score"], record["steps"])
            for label, name, record in results]


if __name__ == "__main__":
    seen, _, attacks, _, _ = verify(ROOT / "blind/results")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("family", "seed", "old_failure", "condition", "method", "score", "steps"))
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(case_results, [(c, seen[c]) for c in attacks if c.target == "release"]):
            out.writerows(rows)
