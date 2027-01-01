"""Causal mass and inertia estimates from measured changes in momentum."""
from collections import deque
from math import cos, sin, sqrt
import numpy as np

from direct.policy import DT, foot, torque

# Equal prior probability on the nominal model and a grid of deviations.
SCALES = np.linspace(.76, 1.24, 49)
BASE = np.full(49, .5 / 48)
BASE[24] = .5
HAZARD = .001


def airborne(o, k):
    """Foot angle, angular speed, ankle speed and pivot velocity in free swing."""
    if (abs(o[k+2]) >= .76 or abs(o[8]) >= 9.7 or abs(o[9]) >= 9.7
            or abs(o[10]) >= 9.7 or abs(o[k+9]) >= 9.7
            or abs(o[k+10]) >= 9.7 or abs(o[k+11]) >= 9.7):
        return None
    thigh = o[k] - o[1]
    shin = thigh + o[k+1]
    angle = shin + o[k+2]
    z = o[0] - .2*cos(o[1]) - .45*cos(thigh) - .50*cos(shin)
    if z + .2*min(0., sin(angle)) < .08:
        return None
    hip_rate = o[k+9] - o[10]
    knee_rate = hip_rate + o[k+10]
    vx = (o[8] - .2*cos(o[1])*o[10] + .45*cos(thigh)*hip_rate
          + .50*cos(shin)*knee_rate)
    vz = (o[9] + .2*sin(o[1])*o[10] + .45*sin(thigh)*hip_rate
          + .50*sin(shin)*knee_rate)
    return angle, knee_rate + o[k+11], o[k+11], vx, vz


def foot_impulse(a, b):
    angle = .5*(a[0]+b[0])
    return (.055665*(b[1]-a[1]) + .31667*((b[4]-a[4]+DT*9.81)*cos(angle)
                                         - (b[3]-a[3])*sin(angle)))


def joint(v0, v1):
    # Joint armatures and damping stay fixed when bodies are rescaled.
    return .01*(v1-v0) + .0004*(v0+v1)


class Mass:
    def __init__(self):
        self.weight = BASE.copy()
        self.mean = 1.
        self.sd = sqrt(BASE @ (SCALES-1.)**2)
        self.n = 0
        self.pitch = 0.
        self.last = 0
        self.feet = {k: deque(maxlen=3) for k in (2, 5)}
        self.older = np.zeros(6)

    def observe(self, t, x, y, z, std):
        """x is the unit-mass impulse. y and z allow either command timing."""
        if abs(x) < .12:
            return
        # A small probability of a switch keeps alternate masses recoverable.
        keep = (1.-HAZARD)**(t-self.last)
        self.weight = keep*self.weight + (1.-keep)*BASE
        self.last = t

        # Integrate out one-step latency, allow outliers and temper serially
        # correlated evidence. Narrow the likelihood only on precise readings.
        def density(impulse):
            return np.exp(-.5*((x-impulse/SCALES)/std)**2)
        likelihood = .8*density(y) + .2*density(z) + .05*std
        self.weight *= np.sqrt(likelihood)
        self.weight /= self.weight.sum()
        self.mean = self.weight @ SCALES
        self.sd = sqrt(self.weight @ (SCALES-self.mean)**2)
        self.n += 1

    def position_impulse(self, t, b, command, prior):
        # Clean angular positions are useful even if the velocities saturate.
        # A centered second difference sees the mean of two consecutive inputs.
        for k, history in self.feet.items():
            history.append(foot(b, k))
            estimate = torque(history)
            if estimate is None:
                continue
            p, q, r = (f[3] for f in history)
            loss = (.01*(r-2*q+p)+.0004*(r-p))/(100*DT**2)
            x = estimate-loss
            if abs(x) > .25:
                y = .5*(command[k]+prior[k])-loss
                z = .5*(prior[k]+self.older[k])-loss
                self.observe(t, x, y, z, .013)
        self.older = prior.copy()

    def update(self, t, a, b, command, prior, sigma):
        # Torso balance about the common hip. Skip joint stops and clipped
        # velocities. At reset, allow the uncertain initial near-limit pose.
        rotation = .004*(a[10]+b[10])
        theta = self.pitch + .5*rotation
        self.pitch += rotation
        if (t == 1 or max(b[2], b[5], a[2], a[5]) < -.04) and (
                max(abs(a[8]), abs(a[9]), abs(a[10]), abs(b[8]), abs(b[9]), abs(b[10])) < 9.7):
            saturated = max(abs(a[11]), abs(a[14]), abs(b[11]), abs(b[14])) >= 9.65
            if t == 1 or not saturated:
                x = (.069246*(b[10]-a[10]) + .733038*(
                    cos(theta)*(b[8]-a[8])-sin(theta)*(b[9]-a[9]+DT*9.81)))
                loss = joint(a[11]+a[14], b[11]+b[14])
                y = .8*(command[0]+command[3])-loss
                z = .8*(prior[0]+prior[3])-loss
                std = sqrt(.006**2 + 1.2*sigma**2 + (.020**2 if saturated else 0.))
                self.observe(t, x, y, z, std)

        # During the steady gait, hips often hit the stops. Free feet supply
        # another measurement, but only when joint velocities are reliable.
        if sigma < .001:
            self.position_impulse(t, b, command, prior)
        if sigma > .012:
            return
        for k in (2, 5):
            first = airborne(a, k)
            if first is None:
                continue
            last = airborne(b, k)
            if last is None:
                continue
            loss = joint(first[2], last[2])
            self.observe(t, foot_impulse(first, last), .8*command[k]-loss,
                         .8*prior[k]-loss, .002 + 2.2*sigma)
