"""Join the frozen observation samples with their hidden labels after evaluation."""

import json
from collections import defaultdict

import numpy as np

from causes.contest import disturbance
from stride.score import verify


def errors(values, mass, friction, sensor, delay):
    med, mean, sd, grip, impact, offset, tilt, chance, noise, _, loss = values
    confident = sd < 0.035
    return {
        "unit_mass": abs(1 - mass),
        "median5": abs(med - mass),
        "posterior": abs(mean - mass),
        "sd": sd,
        "within_2sd": float(abs(mean - mass) <= 2 * sd),
        "confident": int(confident),
        "gated_mass": abs((mean if confident else med) - mass),
        "unit_friction": abs(1 - friction),
        "ground": abs(grip - friction),
        "impact": abs(impact - friction),
        "no_pitch_correction": abs(sensor),
        "fixed_pitch": abs(offset - sensor),
        "trim": abs(tilt - sensor),
        "lag_frequency": delay,
        "lag_score": chance,
        "lag_gap": abs(delay - chance),
        "noise_variance": noise,
        "tracking": int(loss >= 0),
        "alignment": loss if loss >= 0 else None,
    }


def average(rows):
    result = {"n": len(rows)}
    if rows:
        for k in rows[0]:
            items = [r[k] for r in rows if r[k] is not None]
            result[k] = float(np.mean(items)) if items else None
    return result


def summarize(log):
    samples = defaultdict(lambda: defaultdict(list))
    for c, r in log.items():
        if c.trial >= 4:
            continue
        noise, lag, initial, event = disturbance(c)
        onset = event["onset"] if event else 0
        for label, t in (
            ("104", 104),
            ("after100", onset + 100),
            ("after250", onset + 250),
            ("600", 600),
            ("999", 999),
        ):
            rows = [samples[g][label] for g in ("all", c.family)]
            value = r["walker"]["observations"].get(str(t))
            if value is None:
                continue
            true = event if event and t >= onset else initial
            record = errors(
                value,
                true.get("mass_scale", 1.0),
                true.get("friction_scale", 1.0),
                noise[t, 1],
                lag[:t].mean(),
            )
            for group in rows:
                group.append(record)
    return {
        family: {t: average(rows) for t, rows in times.items()} for family, times in samples.items()
    }


if __name__ == "__main__":
    print(json.dumps(summarize(verify()[0]), indent=2, allow_nan=False))
