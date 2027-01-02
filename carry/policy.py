"""Keep verified light-load compensation through isolated ambiguous readings."""

from inertia.posterior import SCALES
from pressure.model import Always


class Smooth(Always):
    def _begin(self, o):
        super()._begin(o)
        self.underload = False
        self.heavy_at = 0

    def _response(self, o, t):
        super()._response(o, t)
        # Wait for additional impulse readings after evidence of a heavier load.
        if self.mass.weight[SCALES >= 1.06].sum() > 0.12:
            self.heavy_at = self.mass.n
        if self.free and self.mass.n - self.heavy_at < 8:
            self.free = self.relax = False
        if self.relax and self.load < 0.945:
            self.underload = True
        if not self.quiet or self.load > 0.98:
            self.underload = False
        if self.underload:
            self.relax = True

    def _act_one(self, obs, step):
        u = super()._act_one(obs, step)
        if self.active and self.relax and self.load < 0.97:
            self.command = u * max(0.8, self.load) ** 0.22
            return self.command.copy()
        return u
