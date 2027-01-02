"""Extract only the six published piecewise Bernoulli schedules, without importing upstream code."""

from pathlib import Path
import ast
import sys
from hashlib import sha256


def tables(path):
    text = Path(path).read_bytes()
    assert (
        sha256(text).hexdigest()
        == "bd086cd9a362818bd540ea954630102dd4aba6a71ad5a1aef420045286383cc5"
    )
    for j in range(6):
        part = text.decode().split(f"if {j} in PROBLEMS:")[1].split(f"if {j + 1} in PROBLEMS:")[0]
        rates = ast.literal_eval(
            part.split('"listOfMeans":')[1].split('"changePoints":')[0].strip().rstrip(",")
        )
        starts = (
            [0, 10000, 12500, 15000, 17500]
            if j == 4
            else [i * 20000 // len(rates) for i in range(len(rates))]
        )
        assert len(rates) == [5, 5, 5, 4, 5, 9][j] and len(rates[0]) == [2, 3, 3, 3, 3, 6][j]
        yield starts, rates


if __name__ == "__main__":
    for starts, rates in tables(sys.argv[1]):
        print(len(rates), len(rates[0]))
        for s, row in zip(starts, rates, strict=True):
            print(s, *row)
