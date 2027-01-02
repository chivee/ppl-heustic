"""Offline measurement audit. Shadow the median controller on its original path."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from causes import world
from causes.observer import Tilt
from direct.score import insist
from inertia.policy import Adaptive
from rescue.contest import RESULTS
from rescue.development.streams import cases
from rescue.policy import Rescue
from rescue.score import verify


class Shadow(Rescue):
    use_pulse = False

    def compensate(self):
        super().compensate()
        self.proposed = self.scale
        Adaptive.compensate(self)


def measure(case):
    tape = world.disturbance(case)
    noise, delay, phys, switch = tape
    onset = switch["onset"] if switch else 0
    tilt = Tilt()
    actor = Shadow().start()
    a = actor.__self__
    records = {}
    first = None
    fold = None

    def listen(o, t):
        nonlocal first, fold
        if t:
            tilt.observe(a.prev, o, t, a.noise)
        u = actor(o, t)
        q = a.position[2:]
        if fold is None and t > 70 and min(q[0] + q[1], q[3] + q[4]) < -3.4:
            fold = t
        if (first is None and (a.blends or a.reductions or a.start_pulse >= 0)) or t in (
            104,
            onset + 100,
            onset + 250,
        ):
            actual = switch if switch and t >= onset else phys
            pdf = a.mass.pdf
            row = {
                "step": t,
                "mass": actual.get("mass_scale", 1.0),
                "median": float(a.mass.mean),
                "mean": float(pdf.mean),
                "sd": float(pdf.sd),
                "scale": float(a.scale),
                "proposed": float(a.proposed),
                "grip": float(a.ground.mean),
                "friction": actual.get("friction_scale", 1.0),
                "pitch_error": float(noise[t, 1]),
                "constant": float(a.pitch_offset),
                "tracking": float(tilt.bias),
                "delay": bool(delay[t]),
                "noise": float(a.noise),
            }
            if first is None and (a.blends or a.reductions or a.start_pulse >= 0):
                first = row | {
                    "mode": "blend" if a.blends else "reduce" if a.reductions else "pulse"
                }
            if t in (104, onset + 100, onset + 250):
                records[str(t)] = row
        return u

    with patch.object(world, "controller", return_value=listen):
        r = world.simulate("shadow", case.seed, tape)
    if fold is not None and (r["steps"] == 1000 or r["steps"] - fold >= 100):
        fold = None
    return {
        "seed": case.seed,
        "family": case.family,
        "onset": onset,
        "first": first,
        "records": records,
        "fold": fold,
        "pulse": a.start_pulse,
        "peak": a.peak,
        **r,
    }


def checked(r, case, rows):
    insist((r["seed"], r["family"]) == (case.seed, case.family), "mixed measurement")
    for name in ("score", "steps"):
        insist(r[name] == rows["median5"][name], "changed median path")
    first = r["first"]
    insist((first["step"] if first else -1) == rows["walker"]["first"], "different trigger")
    if "no_mass" in rows:
        insist(
            r["pulse"] == rows["no_mass"]["alert"] and r["peak"] == rows["no_mass"]["peak"],
            "changed risk",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--known", action="store_true")
    args = p.parse_args()
    if args.known:
        from rescue.contest import run_candidate

        with (RESULTS / "known.jsonl").open() as f:
            for (c, ref), row in zip(list(cases())[:10], map(json.loads, f), strict=True):
                r = measure(c)
                current = run_candidate(c.seed, world.disturbance(c))
                insist(
                    r["seed"] == row["seed"]
                    and current["score"] == row["score"]
                    and current["steps"] == row["steps"],
                    "different outcome",
                )
                checked(r, c, {"median5": ref, "walker": current})
                print(json.dumps(r, separators=(",", ":"), allow_nan=False))
    else:
        log, _, best, extra = verify()
        selected = set(best["median5"])
        group = [c for c in log if c.trial < 4 or c in selected]
        with ProcessPoolExecutor(4) as pool:
            for c, r in zip(group, pool.map(measure, group), strict=True):
                checked(r, c, log[c] | extra.get(c, {}))
                print(json.dumps(r, separators=(",", ":"), allow_nan=False))
