"""Evaluate estimates and interventions on the unselected proposals."""

import json

import numpy as np

from causes.contest import EXTRA, FAMILIES, LANES, disturbance
from causes.score import DIAGNOSTIC, verify


def accuracy(pairs):
    if not pairs:
        return {"n": 0}
    target, estimate = np.asarray(pairs).T
    corr = None
    if np.ptp(target) > 1.0e-9 and np.ptp(estimate) > 1.0e-9:
        corr = float(np.corrcoef(target, estimate)[0, 1])
    return {
        "n": len(pairs),
        "mae": np.mean(np.abs(target - estimate)),
        "nominal_mae": np.mean(np.abs(target - 1.0)),
        "correlation": corr,
    }


def sensor_table(log):
    out = {}
    for f in ("traction", *EXTRA, "drift_lag", "lag_bias", "offset"):
        mid = f in EXTRA
        entries = {}
        relaxed = []
        for c, rows in log.items():
            if c.family != f or c.trial >= 4:
                continue
            noise, _, physics, switch = disturbance(c)
            parameters = switch or physics
            onset = parameters.get("onset", 0)
            result = rows["walker"]
            relaxed.append(result["relaxed"])
            for t in (100, 250) if mid else (104, 250, 600):
                group = entries.setdefault(
                    str(t), {"mass": [], "grip": [], "pitch": [], "covered": []}
                )
                record = result["measurements"].get(str(onset + t))
                if record is None:
                    continue
                m, sd, launch, late, bias = record
                mass = parameters.get("mass_scale", 1.0)
                friction = parameters.get("friction_scale", 1.0)
                group["mass"].append((mass, m))
                group["grip"].append((friction, launch if t == 104 else late))
                group["pitch"].append((noise[onset + t, 1], bias))
                group["covered"].append(abs(m - mass) <= 2 * sd)
        out[f] = {
            "starts": len(relaxed),
            "relaxed": int(np.count_nonzero(relaxed)),
            "mean_relaxed_steps": np.mean(relaxed),
            "steps": {},
        }
        for t, samples in entries.items():
            p = np.array(samples["pitch"])
            out[f]["steps"][t] = {
                "mass": accuracy(samples["mass"]),
                "grip": accuracy(samples["grip"]),
                "pitch_mae": np.mean(abs(p[:, 0] - p[:, 1])) if len(p) else None,
                "zero_pitch_mae": np.mean(abs(p[:, 0])) if len(p) else None,
                "mass_two_sd": np.mean(samples["covered"]) if len(p) else None,
            }
    return out


def effects(log, extra):
    rng = np.random.default_rng(4301)
    diff = np.array(
        [[log[c]["walker"]["score"] - r[m]["score"] for m in DIAGNOSTIC] for c, r in extra.items()]
    ).reshape(len(FAMILIES), LANES, -1)
    out = {}
    for label, families in [
        ("all", FAMILIES),
        ("new", EXTRA),
        ("physical", ("traction", *EXTRA)),
        ("bias", ("drift_lag", "lag_bias", "offset", "combined")),
        *((f, (f,)) for f in FAMILIES),
    ]:
        groups = diff[[FAMILIES.index(f) for f in families]]
        draws = np.zeros((20000, len(DIAGNOSTIC)))
        for group in groups:
            ix = rng.integers(LANES, size=(len(draws), LANES))
            draws += group[ix].mean(1) / len(groups)
        bounds = np.quantile(draws, [0.025, 0.975], axis=0)
        out[label] = {
            m: {
                "n": int(groups[:, :, i].size),
                "mean": groups[:, :, i].mean(),
                "changed": int(np.count_nonzero(groups[:, :, i])),
                "low": bounds[0, i],
                "high": bounds[1, i],
            }
            for i, m in enumerate(DIAGNOSTIC)
        }
    return out


def result(log, extra):
    return {"estimates": sensor_table(log), "contrasts": effects(log, extra)}


if __name__ == "__main__":
    log, _, _, extra = verify()
    print(json.dumps(result(log, extra), indent=2, allow_nan=False))
