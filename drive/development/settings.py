"""Predetermined feedback settings extracted from the offline search."""

import json
import sys
from pathlib import Path

import numpy as np


def settings(folder):
    fast = np.load(folder / "light.npy")[-1]
    fast[0] -= 0.22
    fast[-1] -= 0.10
    safe = np.load(folder / "normal.npy")[32]
    safe[0] -= 0.22
    pooled = np.load(folder / "all.npy")[-1]
    return {
        "fast": fast.tolist(),
        "safe": safe.tolist(),
        "pooled": pooled.tolist(),
        "gain": 100,
        "cost": 300,
    }


if __name__ == "__main__":
    print(json.dumps(settings(Path(sys.argv[1])), indent=2))
