"""A single-window friction posterior from public measurements at contact."""

from pathlib import Path

import numpy as np

WIDTH = 160


def kinetics(x):
    """Momentum changes over three time scales. Body scaling cancels."""
    p, v, w = x[:, 1], x[:, 8], x[:, 9]
    thigh, shin, foot = 4.05789, 2.78136, 3.16673
    legs = 2 * (thigh + shin + foot)
    m = legs + 3.66519
    xx = -0.2 * legs * np.sin(p)
    zz = -0.2 * legs * np.cos(p)
    for i in (2, 5):
        b = x[:, i] - p
        c = b + x[:, i + 1]
        d = c + x[:, i + 2]
        r = 0.225 * thigh + 0.45 * (shin + foot)
        t = 0.25 * shin + 0.50 * foot
        xx += r * np.sin(b) + t * np.sin(c) + 0.1 * foot * np.cos(d)
        zz += -r * np.cos(b) - t * np.cos(c) + 0.1 * foot * np.sin(d)
    out = []
    for span in (2, 4, 7):
        dx = xx[span:] - xx[:-span]
        dz = zz[span:] - zz[:-span]
        smooth = np.ones(span + 1) / (span + 1)
        speed = np.convolve(v, smooth, mode="valid")
        rise = np.convolve(w, smooth, mode="valid")
        vx = speed + dx / (m * span * 0.008)
        vz = rise + dz / (m * span * 0.008)
        fx = vx[span:] - vx[:-span]
        fz = vz[span:] - vz[:-span] + span * 0.008 * 9.81
        out.extend(np.quantile(fx, [0.025, 0.1, 0.9, 0.975]))
        out.extend(np.quantile(fz, [0.5, 0.9, 0.975]))
        for sign in (-1, 1):
            ratio = sign * fx / np.maximum(0.28, fz)
            valid = np.where(fz > np.quantile(fz, 0.82), ratio, -10)
            out.extend(np.quantile(valid, [0.87, 0.94, 0.975]))
            out.append(np.max(valid))
            out.append(np.mean(np.maximum(0.0, sign * fx - 0.65 * fz)))
    return out


def features(x):
    """Filtered body and leg angles, measured velocities, load and noise."""
    z, p, v, w, g, m, s = x[:, [0, 1, 8, 9, 10, 17, 18]].T
    collision = []
    for i in [2, 5]:
        hip = x[:, i] - p
        shin = hip + x[:, i + 1]
        angle = shin + x[:, i + 2]
        depth = z - 0.2 * np.cos(p) - 0.45 * np.cos(hip) - 0.50 * np.cos(shin) - 0.06
        depth += np.minimum(0.2 * np.sin(angle), 0)
        px = (
            -0.2 * np.sin(p)
            + 0.45 * np.sin(hip)
            + 0.50 * np.sin(shin)
            + 0.2 * np.cos(angle) * (angle < 0)
        )
        foot_velocity = v[1:-1] + (px[2:] - px[:-2]) / 0.016
        collision.append((depth[1:-1], foot_velocity, angle[1:-1], x[1:-1, i + 2]))
    gap, slip, ang, joint = np.where(collision[0][0] < collision[1][0], *collision)
    out = [v.mean(), m.mean(), p.mean(), s.mean() ** 0.5, w.std(), g.std()]
    for ar in (gap, abs(slip), v, w, g, np.diff(v), np.diff(w), np.diff(g)):
        out.extend(np.quantile(ar, [0.02, 0.1, 0.5, 0.9, 0.98]))
    mask = gap < np.quantile(gap, 0.18)
    if not mask.any():
        mask = gap == gap.min()
    for ar in (ang, joint, slip, abs(slip), v[1:-1], np.diff(v, 2), w[1:-1], g[1:-1]):
        out.extend((ar[mask].mean(), ar[mask].std()))
    return np.r_[out, kinetics(x)]


def posterior(f, model):
    center, sigma, coef, u = model
    score = (f - center) / sigma @ coef
    loc, sd, grip = u.T
    density = (1.0 + ((score - loc) / sd) ** 2 / 5.0) ** -3 / sd
    weights = density * np.array([0.25, 0.50, 0.25])
    weights /= weights.sum()
    return float(weights @ grip), weights


def load():
    with np.load(Path(__file__).with_name("model.npz")) as model:
        return tuple(model[name] for name in ("center", "scale", "coef", "levels"))
