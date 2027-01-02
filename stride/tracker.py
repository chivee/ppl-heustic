"""Phase distribution, expected reference command and local state feedback."""

from pathlib import Path

import numpy as np
from envpool.mujoco.gym.heuristic import Walker2d

ROOT = Path(__file__).resolve().parent
with np.load(ROOT / "cycle.npz") as f:
    REF = f["reference"]
    K = f["gains"]
    P = f["mix"]
SIZE = len(REF)
EXPAND = [0, 1, 2, 3, 4, 2, 3, 4]
WEIGHTS = np.r_[0.0, 0.65, np.ones(6), P[3] * np.r_[0.04, np.full(8, 0.0023)]]
OFFSETS = np.arange(-4, 5)
INIT = np.arange(SIZE)
BIAS = np.r_[P[15:20][EXPAND], P[23]]
GAINS = P[10:15][EXPAND]


def lerp(table, phase):
    i = int(phase)
    w = phase - i
    return (1.0 - w) * table[i % SIZE] + w * table[(i + 1) % SIZE]


class Cycle:
    def __init__(self, feedback=True):
        self.feedback = feedback
        self.phase = None
        self.prev = None
        self.ref = None
        self.plant = Walker2d()
        self.error = 0.0

    def align(self, x):
        # Circular indexing with an unwrapped, local prediction window.
        fresh = self.phase is None
        target = 0.0 if fresh else self.phase + 1.0
        grid = INIT if fresh else OFFSETS + int(target + 0.5)
        residual = x - REF[grid % SIZE, :17]
        energy = (residual * residual) @ WEIGHTS
        if not fresh:
            energy += P[4] * (grid - target) ** 2
        self.error = energy.min()
        posterior = np.exp((self.error - energy) / P[2])
        if fresh:
            # Average close to phase zero across the wrap.
            peak = np.argmin(energy)
            grid = peak + (grid - peak + SIZE // 2) % SIZE - SIZE // 2
        return float((posterior @ grid) / posterior.sum()) % SIZE

    def track(self, x, step, mass, last):
        phase = self.align(x)
        expected = lerp(REF, phase)
        delta = x - expected[:17]
        if self.phase is not None:
            extrapolate = ((x[1:8] - self.prev) - (expected[1:8] - self.ref)) / 0.008
            delta[10:] += (
                P[5] * (np.clip(extrapolate, -12.0, 12.0) - delta[10:]) * (abs(x[10:]) > 9.5)
            )
        self.prev = x[1:8].copy()
        self.ref = expected[1:8].copy()
        self.phase = phase
        feedback = lerp(K, phase) @ delta if self.feedback else 0.0
        drive = lerp(REF, (phase + P[1]) % SIZE)[17:]
        command = mass ** P[6] * (P[8] * drive + P[0] * feedback)
        o = x.copy()
        o[:8] += P[9] * 0.008 * x[9:]
        o[:9] += BIAS
        o[9:] *= GAINS
        base = mass ** P[20] * (P[21] * self.plant(o[None], step)[0] + P[22] * last)
        return np.clip((1 - P[7]) * np.clip(command, -1.0, 1.0) + P[7] * base, -1.0, 1.0)
