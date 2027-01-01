"""Walker2d-v5, EnvPool 1.4.0. Only the public observation and time enter."""
import numpy as np
from envpool.heuristic import StatefulHeuristic
from envpool.mujoco.gym.heuristic import Walker2d


class WalkerPolicy(StatefulHeuristic, Walker2d):
    """Use start() for one episode, or evaluate(seeds) for independent players."""

    def __init__(self, mode="release"):
        if mode not in ("release", "carry", "cold", "fixed"):
            raise ValueError(mode)
        self.mode = mode

    def estimate(self, obs, step):
        o = np.asarray(obs, dtype=np.float64)
        out = o.copy()
        if step == 0:
            self.variance = np.full(2, .003**2)
            self.noise = 0.
            self.dropped = np.zeros(2, dtype=bool)
            self.used = self.dropped.copy()
            # Public reset distribution is narrowly centered on standing.
            if self.mode != "cold" and abs(o[0] - 1.25) > .009:
                out[:8] = 0.
                out[0] = 1.25
                self.noise = np.mean((o[:8] - out[:8])**2)
        else:
            # Walker omits horizontal position and clips measured speed to +/-10.
            delta = .004 * (o[9:] + self.prev[9:])
            valid = np.maximum(abs(o[9:]), abs(self.prev[9:])) < 9.6
            r = o[:8] - self.prev[:8] - delta
            # Difference noise has twice the single-frame variance for iid noise.
            # Under other shifts this is only an approximate noise scale.
            energy = (valid * r**2).sum() / (2 * max(valid.sum(), 1))
            self.noise = .85*self.noise + .15*min(energy, .09)
            # Diagonal Kalman update for torso height and pitch only.
            pred = self.last + delta[:2]
            prior = self.variance + np.array([1.e-6, 9.e-6])
            gain = prior / (prior + self.noise)
            discard = ~valid[:2] | (self.noise < 3.e-5)
            if self.mode == "carry":
                # Ablate measurement takeover. Keep the same continuous gain.
                discard = np.zeros_like(discard)
            if self.mode == "fixed":
                gain = .35
            self.dropped = self.used & discard
            self.used = ~discard
            self.variance = np.where(discard, min(self.noise, .09), (1 - gain)*prior)
            out[:2] = np.where(discard, o[:2], pred + gain*(o[:2] - pred))
        self.prev = o.copy()
        self.last = out[:2].copy()
        return out

    def _act_one(self, obs, step):
        state = self.estimate(obs, step)
        return Walker2d.__call__(self, state[None], step)[0]
