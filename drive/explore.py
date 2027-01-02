"""Emit an offline sensitivity plot from the measured, frozen branch outcomes."""

import json
from pathlib import Path

from drive.score import read


def dataset(rows):
    data = []
    for i, r in enumerate(rows, 1):
        c = r["case"]
        e = r["estimates"]
        q, p = (e["impulse"][1], e["recent"][1]) if e else (None, None)
        data.append(
            [
                i,
                c["panel"],
                c["group"],
                int(c["mass"] < 0.96),
                q,
                p,
                r["scores"]["safe"]["score"],
                r["scores"]["fast"]["score"],
            ]
        )
    return data


def html(rows):
    data = json.dumps(dataset(rows), allow_nan=False, separators=(",", ":"))
    return Path(__file__).with_name("explore.html").read_text().replace("__BRANCHES__", data)


if __name__ == "__main__":
    print(html(read()))
