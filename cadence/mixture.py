"""Post-hoc mixture sensitivity, retaining every originally selected point."""

import argparse
import json
from pathlib import Path

from cadence.contest import RESULTS
from causes.contest import CONTROLS, TARGETS

ROOT = Path(__file__).parent


def margins(summary):
    def values(group):
        return [
            [float(row["mean"]["walker"] - row["mean"][m]) for m in CONTROLS]
            for t in TARGETS
            for row in [summary["targets"][t][group]]
        ]

    return {g: values(g) for g in ("previous", "added")}


def mix(data, w):
    if not 0 <= w <= 1:
        raise ValueError("share must be in [0,1]")
    return [
        [(1 - w) * a + w * b for a, b in zip(x, y, strict=True)]
        for x, y in zip(data["previous"], data["added"], strict=True)
    ]


def bounds(data):
    # Intersection of the 18 half-lines on which each gap is positive.
    left, right = 0.0, 1.0
    cuts = []
    for i, t in enumerate(TARGETS):
        for j, m in enumerate(CONTROLS):
            a = data["previous"][i][j]
            b = data["added"][i][j]
            if max(a, b) <= 0:
                raise ValueError("empty interval")
            if min(a, b) > 0:
                continue
            cut = a / (a - b)
            if a < b:
                left = max(cut, left)
            else:
                right = min(cut, right)
            cuts.append(
                {"target": t, "control": m, "share": cut, "requires": "above" if a < b else "below"}
            )
    if right <= left:
        raise ValueError("empty interval")
    return {"lower": left, "upper": right, "cuts": cuts}


def html(data):
    doc = (ROOT / "mixture.html").read_text().rstrip()
    payload = json.dumps(
        {"values": data, "bounds": bounds(data)},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return doc.replace("__MIX_DATA__", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--share", type=float, default=0.25)
    p.add_argument("--html", action="store_true")
    args = p.parse_args()
    data = margins(json.loads((RESULTS / "summary.json").read_text()))
    if args.html:
        print(html(data))
    else:
        print(
            json.dumps(
                {
                    **bounds(data),
                    "share": args.share,
                    "differences": {
                        t: dict(zip(CONTROLS, row, strict=True))
                        for t, row in zip(TARGETS, mix(data, args.share), strict=True)
                    },
                },
                indent=2,
                allow_nan=False,
            )
        )
