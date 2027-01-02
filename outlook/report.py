"""Serialize frozen secondary diagnostics, including NumPy integer counts."""

import json

import numpy as np

from outlook.analysis import attribution
from outlook.score import verify


def scalar(x):
    if isinstance(x, np.integer):
        return int(x)
    raise TypeError(type(x).__name__)


if __name__ == "__main__":
    print(json.dumps(attribution(*verify()), indent=2, allow_nan=False, default=scalar))
