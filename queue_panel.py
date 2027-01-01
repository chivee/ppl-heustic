"""Collect the benchmark's own single-action queue simulator and replay controls."""
import contextlib
import csv
import sys

import numpy as np

from upstream import HLE, LAB

SOURCE = HLE / "extensions/activecache"
sys.path.insert(0, str(SOURCE))
with contextlib.redirect_stdout(sys.stderr):
    import simulate as sim

# The third run uses fresh streams, plus a distinct set of held-out batches.
SEEDS = (85340000, 86450000, 87560000)


def collect(batch):
    seed = SEEDS[batch - 1]
    n = 768 if batch <= 2 else 8192
    jobs = np.empty((n, 8), dtype=int)
    potential = np.empty((n, 8, 16, 2), dtype=int)
    masks = np.empty((n, 8), dtype=int)
    paid = np.empty_like(masks)
    if batch <= 2:
        with (SOURCE / f"choices{batch}.csv").open() as f:
            reference = {(int(r['stream']), r['world']): r for r in csv.DictReader(f)
                         if r['budget'] == '6' and r['method'] == 'choose'}
        assert len(reference) == 8 * n
    for i in range(n):
        bank = list(sim.cases(seed + i, 16))
        menu = [row[0] for row in bank]
        jobs[i] = menu[:8]
        for row in bank:
            potential[i, :, row[0]] = sim.observe(row[0], row)
        for w, world in enumerate(sim.worlds):
            bills = {x: potential[i, w, x].tolist() for x in menu}
            action, cost, seq = sim.work(menu, bills, "choose")[0]
            masks[i, w] = sum(int(a) << x for x, a in enumerate(action))
            paid[i, w] = cost
            if batch <= 2:
                ref = reference[i, world]
                assert (int(ref['mask']), int(ref['paid']), ref['order_hex']) == (
                    masks[i, w], cost, ''.join(format(x, 'x') for x in seq))
    hold = np.zeros((8, 16, 2))
    for row in sim.cases(seed + 10000, 8192):
        hold[:, row[0]] += np.asarray(sim.observe(row[0], row)) / 512
    if batch <= 2:
        with (SOURCE / f"holdout{batch}.csv").open() as f:
            for r in csv.DictReader(f):
                assert tuple(hold[sim.worlds.index(r['world']), int(r['x'])]) == (
                    float(r['A']), float(r['B']))
    return dict(jobs=jobs, potential=potential, masks=masks, paid=paid, hold=hold)


def panel(batch):
    path = LAB / "panels" / f"active-{SEEDS[batch-1]}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = collect(batch)
        np.savez_compressed(path, **data)
    with np.load(path, allow_pickle=False) as f:
        assert len(f["jobs"]) == (768 if batch <= 2 else 8192)
        return dict(f)
