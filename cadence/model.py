"""Evidence for delayed commands and drift."""

import numpy as np

MIN_FRAMES = 32  # At least a quarter of the shortest one-second period.
LOG_THREE = float(np.log(3))
DELAY = (np.arange(100) + 0.5) / 100
IN_TIME = np.array([0.05, 0.18, 0.29, 0.48])
LATE = np.array([0.31, 0.34, 0.24, 0.11])
LOG_RATE = np.log(IN_TIME[:, None] + (LATE - IN_TIME)[:, None] * DELAY)


def timing(count):
    """Uniform prior over the lag fraction, also compare with no lag."""
    ll = count @ LOG_RATE
    total = np.logaddexp.reduce(ll)
    p = np.exp(ll - total)
    return [
        float(p @ DELAY),
        float(p[:50].sum()),
        float(total - np.log(len(DELAY)) - count @ np.log(IN_TIME)),
    ]


def trend(height, fit):
    """Gaussian marginal likelihood of drift versus a stationary second level."""
    cut, _, sd, _, _ = fit
    y = np.asarray(height[cut:])
    t = np.arange(len(y)) * 0.008
    x = (y - y.mean()) / sd
    values = []
    for period in (1.0, 1.5, 2.0, 3.0, 4.0):
        w = t * (2 * np.pi / period)
        design = np.c_[np.cos(w), np.sin(w)]
        u = (design - design.mean(0)) * (0.010 / sd)
        # Integrate both independent N(0, 1 cm) coefficients. The constant
        # level is a shared nuisance parameter removed by centering.
        m = np.eye(2) + u.T @ u
        b = u.T @ x
        values.append(0.5 * (b @ np.linalg.solve(m, b) - np.linalg.slogdet(m)[1]))
    return float(np.logaddexp.reduce(values) - np.log(len(values)))
