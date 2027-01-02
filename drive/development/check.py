"""Second screening using genuine closed-loop feedback on Cadence B."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from drive.development.pilot import pilot
from drive.development.settings import settings
from drive.development.snapshots import tasks


def alternatives(folder):
    base = np.load(folder / "light.npy")[-1]
    ret = {"safe": np.asarray(settings(folder)["safe"])}
    for i, (speed, gain) in enumerate(((0.12, 0.05), (0.12, 0.1), (0.12, 0.15), (0.22, 0.1))):
        x = base.copy()
        x[0] -= speed
        x[-1] -= gain
        ret[str(i)] = x
    return ret


def run(folder):
    actions = alternatives(folder)
    pool = list(tasks())
    s = np.load(folder / "data.npz")["snap"]
    rng = np.random.default_rng(101)
    late = np.where((s[:, 20] >= 4125) & (s[:, 1] < 0.96) & (s[:, 35] > 0.92))[0]
    other = np.where((s[:, 20] >= 4125) & (s[:, 1] < 0.96) & (s[:, 35] <= 0.92))[0]
    normal = np.where((s[:, 20] >= 4125) & (s[:, 1] > 0.96))[0]
    sample = np.r_[
        late, rng.choice(other, 40, replace=False), rng.choice(normal, 36, replace=False)
    ]
    rng.shuffle(sample)
    with ProcessPoolExecutor(4) as workers:
        for row in workers.map(pilot, [(pool[i], actions) for i in sample]):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
