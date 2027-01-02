"""Encode NumPy integer counts from the original frozen report without changing its values."""

import json

import numpy as np

from loadguard.study import report, verify


def scalar(x):
    if isinstance(x, np.integer):
        return int(x)
    raise TypeError(type(x).__name__)


if __name__ == "__main__":
    print(json.dumps(report(*verify()), indent=2, allow_nan=False, default=scalar))
