"""Belief-dependent gait selection and rare corrective maneuvers."""

from balance.routing import Router
from balance.safety import Guard


class Balance(Router):
    predict_early = True
    use_guard = True

    def _begin(self, o):
        super()._begin(o)
        self.guard = Guard()

    def _act_one(self, o, t):
        base = super()._act_one(o, t)
        if self.engine is not None or not self.use_guard:
            return base
        u = self.guard.protect(self, o, t, base)
        self.command = u.copy()
        return u
