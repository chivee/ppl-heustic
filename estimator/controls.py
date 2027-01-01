"""Point estimation controls using exactly the frozen measurement extraction."""

from collections import deque
from statistics import median

from inertia.policy import Adaptive
from inertia.posterior import Mass


class Rolling(Mass):
    def __init__(self, width):
        super().__init__()
        self.samples = deque(maxlen=width)
        # Removes the posterior-width gate in Adaptive.compensate. The count
        # and the absolute activation threshold still apply to both estimators.
        self.sd = 0.0

    def observe(self, t, x, y, z, std):
        if abs(x) < 0.12:
            return
        # Prefer timely execution. Use one-step lag if the first ratio is
        # outside the same range allowed to the probabilistic observer.
        for u in (y, z):
            ratio = u / x
            if 0.76 <= ratio <= 1.24:
                self.samples.append(ratio)
                self.mean = median(self.samples)
                self.n += 1
                return


class Point(Adaptive):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def _begin(self, o):
        super()._begin(o)
        self.mass = Rolling(self.width)


class ShadowMass(Mass):
    def __init__(self):
        super().__init__()
        self.short = Rolling(5)
        self.long = Rolling(15)

    def observe(self, t, x, y, z, std):
        super().observe(t, x, y, z, std)
        self.short.observe(t, x, y, z, std)
        self.long.observe(t, x, y, z, std)


class Reference(Adaptive):
    """All observers read identical impulses. None of them steer this agent."""

    def _begin(self, o):
        super()._begin(o)
        self.mass = ShadowMass()

    def compensate(self):
        pass


class Hold(Adaptive):
    """Experimental variant: keep the last compensation during noisy revisions."""

    def compensate(self):
        if self.mass.sd < 0.04 or self.mass.n < 4:
            super().compensate()


def actor(name):
    if name == "median5":
        return Point(5)
    if name == "median15":
        return Point(15)
    return {"reference": Reference, "adaptive": Adaptive, "hold": Hold}[name]()
