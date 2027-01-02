"""Use a second change in vertical position to revoke a stored offset."""

from math import exp

import numpy as np

from joint.policy import Joint


class Reset(Joint):
    def _begin(self, o):
        super()._begin(o)
        self.edge = np.zeros(2)
        self.since = 0
        self.jump = 0.0
        self.clearances = 0

    def _response(self, o, step):
        super()._response(o, step)
        if not step or not self.follow:
            return
        r = o[:2] - self.prev[:2] - 0.004 * (o[9:11] + self.prev[9:11])
        clipped = max(abs(o[10]), abs(self.prev[10])) >= 9.6
        # A broad alternative for a signed change versus a narrow normal
        # innovation. A clipped gyro supplies no evidence for detection.
        v = max(self.spread, 4.0e-6) * 2 + 4e-6
        energy = r[0] ** 2 / v + (0 if clipped else r[1] ** 2 / (v + 1e-5))
        self.jump = 1 / (1 + 100000 * exp(-0.5 * energy))
        if step - self.since > 3 and self.jump > 0.9 and abs(r[0]) > 0.012:
            self.since = step
            residual = abs(self.edge[0] + r[0])
            if abs(self.edge[0]) > 0.008 and residual < max(0.014, abs(self.edge[0]) * 0.4):
                self.edge[:] = 0.0
                self.clearances += 1
            else:
                self.edge[0] = np.clip(self.edge[0] + r[0], -0.07, 0.07)
                self.edge[1] = np.clip(self.edge[1] + r[1], -0.09, 0.09)
        self.offset = self.edge.copy()
