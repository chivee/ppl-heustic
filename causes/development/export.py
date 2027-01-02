"""Convert a development search center into symmetric static feedback."""

import json
from pathlib import Path

import numpy as np


def preset(name, ix):
    p = Path(__file__).parent / (name + ".jsonl")
    x = np.round(json.loads(p.read_text().splitlines()[ix])["center"], 5)
    return (x[1:6] + x[0], x[6:11], x[[11, 12, 14, 15, 16]], x[13], x[17:20], x[20:23])


if __name__ == "__main__":
    print('"""Fixed settings, mirrored across legs."""')
    print()
    print("from direct.settings import feedback")
    for name, i in (("delay", 34), ("mixed", 21)):
        print(f"\n{name.upper()} = feedback(")
        for v in preset(name, i):
            print("    " + str(v.round(5).tolist()) + ",")
        print(")")
