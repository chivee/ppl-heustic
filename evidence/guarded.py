"""Post-reveal candidate. Keep nominal inference until evidence of sensor errors."""

from evidence.model import QuickMass
from inertia.policy import Adaptive
from inertia.posterior import Mass


class GatedMass(QuickMass):
    accelerated = False

    def observe(self, t, x, y, z, std):
        if self.accelerated:
            return super().observe(t, x, y, z, std)
        return Mass.observe(self, t, x, y, z, std)


class Guarded(Adaptive):
    def _begin(self, o):
        super()._begin(o)
        self.mass = GatedMass()

    def _response(self, o, step):
        self.mass.accelerated = self.noisy
        super()._response(o, step)
