"""Causal Walker2d-v5 control using public observations and episode-local actions."""
import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

from blind.observer import WalkerPolicy


class CompensatedWalker(WalkerPolicy):
    """Call start() for a single episode or evaluate(seeds) with EnvPool."""

    def __init__(self, variant="full"):
        super().__init__()
        if variant not in ("full", "no_lead", "no_anchor"):
            raise ValueError(variant)
        self.variant = variant

    def inputs(self, obs, step):
        o = np.asarray(obs, dtype=np.float64)
        prev = self.prev if step else None
        x = self.estimate(o, step)  # v0.3 noise estimate and clipped-angle fallback
        if step == 0:
            # A reset outside the public standing pose support is suspect.
            self.disturbed = abs(o[0]-1.25) > .0051 or abs(o[1:]).max() > .0051
            self.z = 1.25 if self.disturbed else o[0]
            self.lag = .2
            self.lead_until = 0
            self.missed_start = False
            self.command = self.change = None
            self.pitch_offset = o[1] if self.disturbed and abs(o[2:]).max() < .04 else 0.
            if self.disturbed and self.variant != "no_anchor":
                x[:8] = 0.
                x[0] = self.z
            return x

        # If the first command had almost no effect, suspect delayed execution.
        dz = .004 * (o[9] + prev[9])
        if step == 1:
            self.missed_start = abs(o[11:]).max() < 1.
            if self.missed_start:
                self.lag = 1.
        else:
            # Angular acceleration normally aligns with a change of torque.
            # A weak response is evidence for latency, not an observed delay tag.
            dv, du = o[11:] - prev[11:], self.change
            alignment = (dv @ du) / (.01 + np.sqrt((dv @ dv) * (du @ du)))
            evidence = max(-.5, min(1.5, (.21 - alignment) / .45))
            self.lag = .975*self.lag + .025*evidence

        # Preserve the original gait until the public signals contradict it.
        self.disturbed = (self.disturbed or self.missed_start or
                          abs(o[9:]).max() > 10.0001 or
                          abs(o[0] - prev[0] - dz) > .01 or self.lag > .50)
        if not self.disturbed:
            self.z = o[0]
            return o

        # Persistent offsets do not disappear by averaging. Anchor height to
        # odometry when increments are quiet. Fuse more often as drift grows.
        noise = min(1., max(0., (self.noise - .00025) / .0006))
        if self.variant != "no_anchor":
            self.z += dz
            self.z += (.0001 + .018*noise) * (o[0] - self.z)
            x[0] = self.z
            x[1] -= (1-noise)*self.pitch_offset

        # Advance joint positions and temper derivative feedback under latency.
        # Hold compensation briefly to avoid toggling on individual contacts.
        if self.lag > .46:
            self.lead_until = step + 60
        if self.variant != "no_lead" and (self.missed_start or step < self.lead_until):
            lag = max(0., min(self.lag, 1.))
            if self.missed_start:
                lead, gain = 1. + .5*lag, .8
            else:
                lead = (.5 + lag) * (1-noise)
                gain = .86 - .1*lag
                gain += (1-gain)*noise
            x[:8] += .008*lead*o[9:]
            x[9:] *= gain
        return x

    def _act_one(self, obs, step):
        x = self.inputs(obs, step)
        action = Walker2d.__call__(self, x[None], step)[0]
        if self.command is not None:
            self.change = action - self.command
        self.command = action.copy()
        return action
