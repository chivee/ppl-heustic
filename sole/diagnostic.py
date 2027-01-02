"""Post-reveal analysis only. Reuse recorded returns after the common decision point."""

import json

import numpy as np

from sole.score import verify


def sensitivity(data, method, threshold):
    def use_shorter(r):
        p = r["probe"]
        return p and p[method] > 0.95 and abs(p["pitch"]) > threshold

    choice = [("shorter" if use_shorter(r) else "faster") for r in data]
    selected = [r["rows"][m] for m, r in zip(choice, data, strict=True)]
    gaps = np.array(
        [
            picked["score"] - r["rows"]["faster"]["score"]
            for picked, r in zip(selected, data, strict=True)
        ]
    )
    paired = gaps.reshape(-1, 8).mean(1)
    return {
        "shorter": choice.count("shorter"),
        "mean": np.mean([r["score"] for r in selected]),
        "full": sum(r["steps"] == 1000 for r in selected),
        "delta": paired.mean(),
        "positive_seeds": int((paired > 0).sum()),
        "negative_seeds": int((paired < 0).sum()),
        "without_best_seed": np.sort(paired)[:-1].mean(),
        "without_best_three": np.sort(paired)[:-3].mean(),
    }


def summarize(data):
    curves = {m: [sensitivity(data, m, k / 100) for k in range(8)] for m in ("posterior", "short")}
    failures = []
    for r in data:
        c = r["case"]
        times = {m: r["rows"][m]["steps"] for m in ("stay", "shorter", "faster", "adaptive")}
        if min(times.values()) < 1000:
            failures.append({"seed": c["seed"], "code": c["code"], "steps": times})
    return {"thresholds": [k / 100 for k in range(8)], "curves": curves, "early": failures}


if __name__ == "__main__":
    print(json.dumps(summarize(verify()), indent=2, allow_nan=False))
