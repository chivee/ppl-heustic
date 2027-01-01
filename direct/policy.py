"""Action-response checks and state feedback for Walker2d-v5, EnvPool 1.4.0."""
from collections import deque
from math import sin, cos

import numpy as np
from envpool.heuristic import StatefulHeuristic
from envpool.mujoco.gym.heuristic import Walker2d

from direct.settings import DELAY, NOISY

DT = .008
# Typical missing signed angular displacements when both speed samples clip.
EXCESS = np.array([.034, .065, .09, .13, .065, .09, .13])


def foot(o, i):
    """Heel coordinates relative to horizontal root motion and absolute foot angle."""
    thigh = o[i] - o[1]
    shin = thigh + o[i+1]
    ankle = o[i+2]
    angle = shin + ankle
    x = -.2*sin(o[1]) + .45*sin(thigh) + .50*sin(shin)
    z = o[0] - .2*cos(o[1]) - .45*cos(thigh) - .50*cos(shin)
    gap = z + .2*min(0., sin(angle)) - .06
    clear = gap > .005 and abs(ankle) < .775 and abs(o[8]) < 9.99
    return x, z, angle, ankle, clear, o[8]


def torque(window):
    """Estimate normalized ankle torque during free swing, centered on frame two."""
    if len(window) < 3 or not all(frame[4] for frame in window):
        return None
    a, b, c = window
    # Central differences multiplied by dt^2. The public observation skips
    # horizontal root position, so recover its second difference from speed.
    dx = c[0] - 2*b[0] + a[0] + .5*DT*(c[5]-a[5])
    dz = c[1] - 2*b[1] + a[1] + DT**2*9.81
    dtheta = c[2] - 2*b[2] + a[2]
    dankle = c[3] - 2*b[3] + a[3]
    # Rigid foot moment, joint armature, translating pivot, viscous damping.
    moment = (.055665*dtheta + .01*dankle
              + .31667*(dz*cos(b[2]) - dx*sin(b[2]))
              + .05*DT*(c[3]-a[3]))
    return moment / (100*DT**2)


class Walker(StatefulHeuristic, Walker2d):
    """One actor per episode. There is no environment or reward argument."""

    def _begin(self, o):
        self.frames = [deque(maxlen=3), deque(maxlen=3)]
        self.command = np.zeros(6)
        self.prior = np.zeros(6)
        self.lag = .2
        self.noise = 0.
        self.variance = np.zeros(7)
        peak = abs(o[2:]).max()
        self.noisy = peak > .0051 or abs(o[0]-1.25) > .0051 or abs(o[1]) > .0051
        self.pitch_offset = o[1] if self.noisy and peak < .04 else 0.
        self.active = self.noisy

    def _response(self, o, step):
        if self.active:
            return
        for i, window in zip((2, 5), self.frames):
            window.append(foot(o, i))
            inferred = torque(window)
            if inferred is not None:
                requested = .5*(self.command[i] + self.prior[i])
                if abs(inferred - requested) > .115:
                    self.active = True

    def _sense(self, o, step):
        if step == 0:
            self._begin(o)
        self._response(o, step)
        x = o.copy()
        if step == 0:
            if self.noisy:
                x[:8] = 0.
                x[0] = 1.25
        else:
            speed = abs(o[11:]).max()
            delta = .004*(o[9:] + self.prev[9:])
            residual = o[:8] - self.prev[:8] - delta
            if step == 1:
                if speed < 1.:
                    self.lag = 1.
            else:
                dv = o[11:] - self.prev[11:]
                du = self.command - self.prior
                corr = (dv@du) / (.01 + np.sqrt((dv@dv)*(du@du)))
                self.lag = .975*self.lag + .025*max(-.5, min(1.5, (.21-corr)/.45))
            self.noisy = self.noisy or speed > 10.0001 or abs(residual[0]) > .01
            self.active = self.active or self.noisy or self.lag > .5
            if self.noisy:
                valid = np.maximum(abs(o[9:]), abs(self.prev[9:])) < 9.6
                energy_sum = np.sum(valid*residual**2)
                energy = energy_sum / (2*max(1, valid.sum()))
                self.noise = .85*self.noise + .15*min(.09, energy)
                w = min(1., max(0., (self.noise-.00025)/.0006))
                pred = self.position + delta
                x[0] = pred[0] + (.0001+.018*w)*(o[0]-pred[0])
                # Censored speed is a bound, not an exact displacement. Broaden
                # the prediction and correct its mean along the direction of travel.
                caps = (abs(o[10:]) >= 9.6).astype(int) + (abs(self.prev[10:]) >= 9.6)
                direction = np.where(o[10:]+self.prev[10:] > 0, 1., -1.)
                extra = direction*EXCESS*np.choose(caps, [0., .16, 1.])
                prior = self.variance + np.choose(caps, [1.6e-5, 2.7e-4, .64*EXCESS**2])
                variance = max(self.noise, .03*energy_sum)
                gain = prior / (prior + variance)
                self.variance = prior*(1-gain)
                x[1:8] -= (1-gain)*(o[1:8]-pred[1:]-extra)
        self.prev = o.copy()
        self.position = x[:8].copy()
        return x

    def _act_one(self, obs, step):
        o = np.asarray(obs, dtype=np.float64)
        x = self._sense(o, step)
        if self.active:
            cfg = NOISY if self.noisy else DELAY
            lead, gain, bias, output, history = cfg
            x[:8] += DT*lead*o[9:]
            x[9:] *= gain
            x[:9] += bias
            x[1] -= self.pitch_offset
        action = Walker2d.__call__(self, x[None], step)[0]
        if self.active:
            action = np.clip(output*action + history*self.command, -1., 1.)
        self.prior, self.command = self.command, action.copy()
        return action
