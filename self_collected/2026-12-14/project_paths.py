"""Locations for the historical EBV modules and local training data."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
_legacy = Path("F:/Programs/Eye_gaze")
RESEARCH = Path(os.environ.get(
    "EYE_GAZE_ROOT", _legacy if _legacy.is_dir() else PROJECT / "research"
)).expanduser().resolve()
