"""Follow-up pilots using previously public causes cases. Excluded from Rescue."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from envpool.mujoco.gym.heuristic import Walker2d

from blind.challenge import Case
from causes import world
from causes.contest import disturbance
from causes.observer import Tilt
from rescue.policy import Rescue


class Quiet(Rescue):
    use_mass = False
    use_pulse = False
    step = 380
    gradual = False
    maximum = 1.0

    def _begin(self, o):
        super()._begin(o)
        self.tilt = Tilt()
        self.valid = True
        self.eligible = False
        self.restored = False
        self.switched = -1
        self.miss = 0
        self.changes = 0
        self.hits = 0
        self.base = self.mass.observe
        self.mass.observe = self.read

    def read(self, t, x, y, z, std):
        self.base(t, x, y, z, std)
        if abs(x) < 0.12 or t < 3 or std > 0.055:
            return
        # only ask whether a nominal mass is plausible
        sigma = max(std, 0.016)
        a, b = abs(x - y) / sigma, abs(x - z) / sigma
        if a <= 1.5 and b >= 4.5:
            self.hits += 1
        if b <= 1.5 and a >= 4.5:
            self.miss += 1

    def _response(self, o, step):
        if step and self.noisy:
            self.tilt.observe(self.prev, o, step, self.noise)
            if self.tilt.change > 0.60:
                self.changes += 1
            if abs(o[0] - self.prev[0] - 0.004 * (o[9] + self.prev[9])) > 0.04:
                self.changes += 1
        super()._response(o, step)
        self.valid &= (
            self.noise < 0.00012
            and abs(self.tilt.bias) < 0.022
            and self.miss <= 3
            and self.changes == 0
        )
        p = self.mass.pdf
        if step == 90:
            self.eligible = p.n >= 3 and abs(p.mean - 1) < 0.03
        if (
            self.valid
            and self.eligible
            and self.noisy
            and step >= self.step
            and self.hits >= 8
            and abs(p.mean - 1.0) < 0.019
            and p.sd < 0.026
            and abs(self.mass.mean - 1.0) < 0.02
        ):
            self.restored = True
        if not self.valid or abs(p.mean - 1.0) > 0.05:
            self.restored = False
        if self.restored and self.switched < 0:
            self.switched = step

    def _act_one(self, o, step):
        a = super()._act_one(o, step)
        if self.restored:
            self.command = Walker2d.__call__(self, o[None], step)[0]
            if self.gradual:
                weight = self.maximum * min(1.0, (step - self.switched + 1) * 0.008)
                self.command = (1.0 - weight) * a + weight * self.command
            return self.command.copy()
        return a


def trial(task):
    case, row, start, gradual, maximum = task
    act = Quiet().start()
    act.__self__.gradual = gradual
    act.__self__.step = start
    act.__self__.maximum = maximum
    with patch.object(world, "controller", return_value=act):
        r = world.simulate("dev", case.seed, disturbance(case))
    a = act.__self__
    if a.switched < 0 and r != row:
        raise ValueError("baseline changed")
    return [
        case.seed,
        case.trial,
        a.switched,
        a.miss,
        a.hits,
        a.changes,
        r["steps"],
        r["score"] - row["score"],
    ]


def sample(f):
    for line in Path("causes/results/search.jsonl").read_text().splitlines():
        q = json.loads(line)
        c = Case(**q["case"])
        if c.family == f:
            yield c, q["rows"]["median5"]


FAMILIES = ("surface", "unload", "combined", "offset", "drift_lag", "lag_bias")


def record(start, gradual, maximum, family, row):
    seed, proposal, first, miss, hit, changes, steps, delta = row
    return {
        "start": start,
        "maximum": maximum,
        "gradual": bool(gradual),
        "family": family,
        "seed": int(seed),
        "proposal": int(proposal),
        "first": int(first),
        "miss": int(miss),
        "hit": int(hit),
        "changes": int(changes),
        "steps": int(steps),
        "delta": float(delta),
    }


def plans():
    yield 380, False, 1.0, FAMILIES
    for start, gradual in ((520, True), (380, True), (520, False)):
        yield start, gradual, 1.0, ("surface",)
    for maximum in (0.25, 0.50, 0.75):
        yield 380, True, maximum, ("surface",)


def run(pool, plan):
    start, gradual, maximum, group = plan
    for f in group:
        tasks = [(*t, start, gradual, maximum) for t in sample(f) if t[0].trial < 4]
        for row in pool.map(trial, tasks):
            yield record(start, gradual, maximum, f, row)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for plan in plans():
            for row in run(pool, plan):
                print(json.dumps(row, separators=(",", ":")))
