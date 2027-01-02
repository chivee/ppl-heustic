"""Use the same figure scales and labels as the six-target report."""

import json
from pathlib import Path
from unittest.mock import patch

import rescue.plot as figure

if __name__ == "__main__":
    root = Path(__file__).parent / "results"
    with patch.object(figure, "ROOT", root):
        figure.draw(
            *(json.loads((root / (k + ".json")).read_text()) for k in ("summary", "selection"))
        )
