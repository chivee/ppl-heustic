"""Public-sensor evidence for tilt bias, traction and changes of load."""

from math import cos, exp, sin, sqrt

from evidence.model import QuickMass
from inertia.posterior import Mass


def contact(o):
    """Lowest point and estimated tangential speed of its foot segment."""
    z, pitch, vx, spin = o[0], o[1], o[8], o[10]
    gap, speed = float("inf"), 0.0
    for k in (2, 5):
        hip = o[k] - pitch
        shin = hip + o[k + 1]
        ankle = shin + o[k + 2]
        dh = o[k + 9] - spin
        ds = dh + o[k + 10]
        da = ds + o[k + 11]
        toe = min(0.0, 0.2 * sin(ankle))
        h = z - 0.2 * cos(pitch) - 0.45 * cos(hip) - 0.50 * cos(shin) + toe - 0.06
        if h < gap:
            gap = h
            speed = (
                vx
                - 0.2 * cos(pitch) * spin
                + 0.45 * cos(hip) * dh
                + 0.5 * cos(shin) * ds
                - toe * da
            )
    return gap, speed


class Ground:
    """Posterior over low, ordinary, and high grip during the initial push."""

    def __init__(self):
        self.total = 0.0
        self.count = 0
        self.low = self.high = 0.25
        self.mean = 1.0
        self.velocity = None
        self.ratios = []
        self.running = 1.0

    def observe(self, o, step):
        if step >= 105:
            vel = momentum(o)
            if self.velocity is not None:
                dz = vel[1] - self.velocity[1] + 0.07848
                if dz > 0.3:
                    self.ratios.append((self.velocity[0] - vel[0]) / dz)
            self.velocity = vel
            if len(self.ratios) == 32:
                # The upper quartile of braking response weakly separates
                # surfaces. Temper it heavily because joint speeds clip.
                q = sorted(self.ratios)[23]
                odds = max(-3.0, min(3.0, (q - 0.44) * 3.0))
                self.running = 1.0 + 0.25 * (2.0 / (1.0 + exp(-odds)) - 1.0)
                self.ratios.clear()
            return
        gap, speed = contact(o)
        if gap < 0.02:
            self.total += min(3.0, abs(speed))
            self.count += 1
        if step != 104 or self.count < 10:
            return
        # Correlated samples: uncertainty does not vanish at high frame counts.
        slip = self.total / self.count
        var = 0.19**2 + 0.09 / self.count
        low, normal, high = [exp(-0.5 * (slip - mu) ** 2 / var) for mu in (0.83, 0.60, 0.31)]
        norm = low + 2 * normal + high
        self.low, self.high = low / norm, high / norm
        self.mean = 1.0 + 0.24 * (self.high - self.low)


class Tilt:
    """Compare angle jumps with gyroscope increments, allowing sensor resets."""

    def __init__(self):
        self.turn = 0.0
        self.bias = 0.0
        self.change = 0.0
        self.total = 0.0
        self.count = 0

    def observe(self, a, b, step, noise):
        self.change = 0.0
        delta = 0.004 * (a[10] + b[10])
        self.turn += delta
        if max(abs(a[10]), abs(b[10])) >= 9.6:
            return
        if step <= 8:
            # Use the narrow reset distribution only while spin is observable.
            if noise < 0.0005 and abs(b[1] - self.turn) < 0.14:
                self.total += b[1] - self.turn
                self.count += 1
                self.bias = self.total / (self.count + 0.4)
            return
        r = b[1] - a[1] - delta
        var = 0.003**2 + 2 * max(noise, 0.00001)
        if abs(r) < 0.018 or abs(r) > 0.16:
            return
        # A jump in other channels argues for a burst of noise instead.
        for k in range(2, 8):
            if max(abs(b[k + 9]), abs(a[k + 9])) < 9.6:
                e = b[k] - a[k] - 0.004 * (a[k + 9] + b[k + 9])
                var = max(var, 0.30 * e * e)
        wide = var + 0.060**2
        odds = 150.0 * sqrt(wide / var) * exp(-0.5 * r * r * (1 / var - 1 / wide))
        self.change = 1.0 / (1.0 + odds)
        if self.change > 0.65:
            proposed = self.bias + self.change * r
            self.bias = 0.0 if abs(proposed) < 0.018 else max(-0.09, min(0.09, proposed))


class Load(QuickMass):
    """Track using reliable impulses. Suppress contaminated torque evidence."""

    def __init__(self):
        super().__init__()
        self.fast = False
        self.dirty = False

    def observe(self, t, x, y, z, std):
        if self.dirty or (t > 40 and std > 0.043):
            return
        if self.fast:
            return super().observe(t, x, y, z, std)
        Mass.observe(self, t, x, y, z, std)


def momentum(o):
    """Approximate center-of-mass velocity (body scaling cancels)."""
    thigh, shin, foot = 4.05789, 2.78136, 3.16673
    legs = 2 * (thigh + shin + foot)
    mass = 3.66519 + legs
    dx = -0.2 * legs * cos(o[1]) * o[10]
    dz = -0.2 * legs * sin(o[1]) * o[10]
    for k in (2, 5):
        hip = o[k] - o[1]
        knee = hip + o[k + 1]
        angle = knee + o[k + 2]
        dh = o[k + 9] - o[10]
        ds = dh + o[k + 10]
        da = ds + o[k + 11]
        h = (0.225 * thigh + 0.45 * (shin + foot)) * dh
        s = (0.25 * shin + 0.50 * foot) * ds
        a = 0.1 * foot * da
        dx += h * cos(hip) + s * cos(knee) - a * sin(angle)
        dz += h * sin(hip) + s * sin(knee) + a * cos(angle)
    return o[8] + dx / mass, o[9] + dz / mass
