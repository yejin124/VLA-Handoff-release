"""Write recomputed analyses away from the released measurements."""
import os
from pathlib import Path


def result_directory() -> Path:
    root = Path(__file__).resolve().parents[2]
    path = Path(os.environ.get("VLA_RESULTS_DIR", root / "paper/build/recomputed"))
    path.mkdir(parents=True, exist_ok=True)
    return path
