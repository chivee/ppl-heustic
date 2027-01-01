"""HL policy for Walker2d. One instance per episode, public sensors only."""
from math import sqrt
import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d
from direct.policy import Walker, DT, EXCESS
from inertia.settings import NOISY, DELAY, LIGHT, HEAVY, NOISY_FILTER, LIGHT_FILTER
from inertia.posterior import Mass


class Adaptive(Walker):
    def _begin(self, o):
        super()._begin(o)
        self.mass = Mass()
        self.scale = 1.

    def _response(self, o, step):
        super()._response(o, step)
        if not step:
            return
        if step == 1:
            sigma = max(.004, np.median(np.abs(self.prev[2:]))*1.5)
        elif self.noisy:
            sigma = max(.004, sqrt(self.noise))
        else:
            sigma = .0005
        self.mass.update(step, self.prev, o, self.command, self.prior, sigma)
        self.compensate()

    def compensate(self):
        m = self.mass.mean
        if abs(m-1.) > max(.05, 3*self.mass.sd) and self.mass.n >= 3:
            self.active = True
        # Partial torque rescaling leaves headroom near actuator limits.
        self.scale = m**.82 if abs(m-1.) > .02 else 1.

    def light(self, step):
        # A conservative first push before any response has been observed.
        return step == 0 or self.scale < .971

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
            delta = .004*(o[9:]+self.prev[9:])
            residual = o[:8]-self.prev[:8]-delta
            if step == 1:
                if speed < 1.:
                    self.lag = 1.
            elif not self.active:
                dv = o[11:]-self.prev[11:]
                du = self.command-self.prior
                corr = (dv@du)/(.01+sqrt((dv@dv)*(du@du)))
                self.lag = .975*self.lag+.025*max(-.5, min(1.5, (.21-corr)/.45))
            self.noisy = self.noisy or speed > 10.0001 or abs(residual[0]) > .01
            self.active = self.active or self.noisy or self.lag > .5
            if self.noisy:
                z_gain, excess, diffusion = LIGHT_FILTER if self.light(step) else NOISY_FILTER
                valid = np.maximum(abs(o[9:]), abs(self.prev[9:])) < 9.6
                energy_sum = np.sum(valid*residual**2)
                energy = energy_sum / (2*max(1, valid.sum()))
                self.noise = .85*self.noise + .15*min(.09, energy)
                w = min(1., max(0., (self.noise-.00025)/.0006))
                pred = self.position+delta
                x[0] = pred[0]+(.0001+.018*w*z_gain)*(o[0]-pred[0])
                caps = (abs(o[10:]) >= 9.6).astype(int)+(abs(self.prev[10:]) >= 9.6)
                direction = np.where(o[10:]+self.prev[10:] > 0, 1., -1.)
                extra = direction*EXCESS*np.choose(caps, [0., .16, 1.])*excess
                prior = self.variance+np.choose(caps, [1.6e-5, 2.7e-4, .64*EXCESS**2])*diffusion
                variance = max(self.noise, .03*energy_sum)
                gain = prior/(prior+variance)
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
            if self.noisy and self.light(step):
                cfg = LIGHT
            if self.scale > 1.055:
                cfg = HEAVY
            lead, gain, bias, output, history = cfg
            x[:8] += DT*lead*o[9:]
            x[9:] *= gain
            x[:9] += bias
            x[1] -= self.pitch_offset
        action = Walker2d.__call__(self, x[None], step)[0]
        if self.active:
            action = np.clip(self.scale*(output*action + history*self.command), -1., 1.)
        self.prior, self.command = self.command, action.copy()
        return action
