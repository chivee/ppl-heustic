"""Paths to a read-only snapshot of What Heuristic Learning Leaves Behind."""
import os
from pathlib import Path

SHA = "1eee18e784b768a96a762386da5f245502f4fa72"
LAB = Path(os.getenv("PPL_LAB", "/workspace/ppl-lab"))
HLE = LAB / f"heuristic-learning-experiments-{SHA}"
PANEL = LAB / "panels" / "adaptive-20260821"
WAVE = 20260821
STREAMS, LENGTH = 64, 48
