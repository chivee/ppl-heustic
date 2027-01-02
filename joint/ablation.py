"""Post-disclosure component checks on already attacked points. No reselection."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

from joint.policy import Joint, NoCorrection
from joint.score import verify
from joint.study import disturbance, measure


class Partial(NoCorrection):
    component = 0

    def _act_one(self, obs, step):
        action = super()._act_one(obs, step)
        if not self.follow:
            return action
        x = obs.copy()
        j = self.component
        x[j] -= self.offset[j]
        u = Walker2d.__call__(self, x[None], step)[0]
        self.command = u * min(1.0, max(0.8, self.load)) ** self.power
        return self.command.copy()


class Pitch(Partial):
    component = 1


class Limited(Joint):
    def _response(self, o, step):
        super()._response(o, step)
        # Avoid accumulating unbounded corrections with clipped gyros.
        self.offset[:] = np.clip(self.offset, [-0.07, -0.09], [0.07, 0.09])


def replay(c):
    tape = disturbance(c)
    return {
        "seed": c.seed,
        "family": c.family,
        "rows": {
            name: measure(c, tape, cls)
            for name, cls in (("height", Partial), ("pitch", Pitch), ("limited", Limited))
        },
    }


if __name__ == "__main__":
    _, picks = verify()
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(replay, picks):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))
