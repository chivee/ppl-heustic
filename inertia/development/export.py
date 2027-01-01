"""Regenerate the small deployment file from recorded local search centers."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SELECTED = (
    ("delay", 40, "DELAY"),
    ("mixed", 12, "NOISY"),
    ("mixed", 48, "LIGHT"),
    ("heavy", 26, "HEAVY"),
)


def export():
    print('"""Mirror each per-leg setting across the two sides."""')
    print("import numpy as np\nfrom direct.settings import feedback\n")
    for name, index, label in SELECTED:
        raw = (ROOT / (name + ".jsonl")).read_text().splitlines()
        x = np.round(json.loads(raw[index]), 5)
        if name == "mixed":
            print(f"\n{label}_FILTER = np.exp({x[23:].tolist()})")
        print(f"\n{label} = feedback(")
        for a in (x[1:6] + x[0], x[6:11], x[[11, 12, 14, 15, 16]], x[13], x[17:20], x[20:23]):
            print("    " + str(a.round(5).tolist()) + ",")
        print(")")


if __name__ == "__main__":
    export()
