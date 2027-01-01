"""Post-hoc physics/observation ablations on the 24 selected traction attacks."""
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import sys

import numpy as np
from direct.attack import merit, tape
from direct.rollout import simulate
from direct.score import verify


def evaluate(job):
    case, row = job
    observation, delay, physics = tape(case)
    if delay.any():
        raise ValueError("unexpected delay")
    mass, friction = physics["mass_scale"], physics["friction_scale"]
    results = []
    for m, f, o in product((1, 0), repeat=3):
        config = dict(mass_scale=mass if m else 1., friction_scale=friction if f else 1.)
        tape_variant = (observation if o else np.zeros_like(observation), delay, config)
        outcome = simulate("direct", case.seed, tape_variant)
        if m and f and o and outcome != row["direct"]:
            raise ValueError("original trajectory changed")
        results.append((case.seed, case.trial, int(merit(row)[0]), config["mass_scale"],
                        config["friction_scale"], o, outcome["score"], outcome["steps"]))
    return results


if __name__ == "__main__":
    log, picks, _, _ = verify()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("seed", "trial", "original_break", "mass_scale", "friction_scale",
                     "observations_perturbed", "return", "steps"))
    jobs = [(c, log[c]) for c in picks if c.family == "traction"]
    with ProcessPoolExecutor(2) as pool:
        for rows in pool.map(evaluate, jobs):
            writer.writerows(rows)
