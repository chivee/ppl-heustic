"""Sensitivity to budget, with the same definitions as the previous contest."""

import json

from rescue.selection import sensitivity
from stride.score import verify

if __name__ == "__main__":
    print(json.dumps(sensitivity(*verify()[:3]), indent=2, allow_nan=False))
