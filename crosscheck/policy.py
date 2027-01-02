"""Check whether a second public measurement supports a change of control."""

from outlook.policy import Intervention, Outlook
from stride.tracker import GAINS


class Projection:
    """Shorten look-ahead in the original control branch after strong contact."""

    def __init__(self, target):
        self.target = target

    def __call__(self, o, t):
        y = o.copy()
        y[:, :8] -= 0.20 * 0.008 * y[:, 9:] / GAINS
        return self.target(y, t)


class Timing(Intervention):
    def trigger(self, t, f, agent, proactive=True):
        cue = super().trigger(t, f, agent, proactive)
        if cue is None:
            return None
        # A falling launch with startup lag is different from a delayed
        # command arriving after an initially well-timed push.
        startup = agent.opportunity == "drop" and agent.require_launch and not agent.launch
        # Corrective timing becomes unreliable when delayed impulses dominate.
        unreliable = (
            agent.opportunity == "fold" and agent.require_delivery and agent.mass.lag_chance > 0.40
        )
        if startup or unreliable:
            self.declined = True
            return None
        return cue


class Crosscheck(Outlook):
    require_launch = True
    require_delivery = True
    require_height = True
    use_trim = True
    use_projection = True
    refine_phase = True

    def _begin(self, o):
        super()._begin(o)
        self.guard = Timing()
        self.previous_vertical = None
        self.displacement = 0.0
        self.shift = 0.0
        self.launch = False
        self.opening = None
        self.raw_tilt = 0.0
        self.corrected = 0
        self.projected = False

    def adjust(self):
        super().adjust()
        if (
            self.refine_phase
            and self.use_projection
            and self.use_contact
            and self.choice == "hold"
            and self.belief[3] > 0.35
        ):
            self.engine.plant = Projection(self.engine.plant)
            self.projected = True

    def _sense(self, o, step):
        x = super()._sense(o, step)
        if step == 12:
            self.opening = (self.mass.late, self.mass.early)
            self.launch = self.mass.late > 0 and self.mass.lag_chance > 0.10
        if self.previous_vertical is not None:
            self.displacement += 0.004 * (self.previous_vertical + o[9])
        self.previous_vertical = o[9]
        self.shift = 0.75 * self.shift + 0.25 * (o[0] - 1.25 - self.displacement)
        # Suppress unsupported corrections without discarding the running
        # estimate. The estimate is restored after selecting this action.
        self.raw_tilt = self.tilt.bias
        if self.engine is not None:
            if not self.use_trim or (
                self.refine_phase and self.require_height and abs(self.shift) < 0.015
            ):
                self.tilt.bias = 0.0
            else:
                self.corrected += int(self.track_bias and self.tilt.bias != 0.0)
        return x

    def _act_one(self, o, t):
        u = super()._act_one(o, t)
        self.tilt.bias = self.raw_tilt
        return u
