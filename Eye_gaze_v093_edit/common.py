"""Project-wide path helpers.

Relative paths are resolved from this file's directory, so scripts work the
same way regardless of the current working directory.
"""

import os
from pathlib import Path
from typing import Union


PathLike = Union[str, Path]

PROJECT_ROOT = Path(__file__).resolve().parent
WINDOWS_SOURCE_PROJECT_ROOT = Path(r"E:\work\Programming\Eye_gaze")
LINUX_SOURCE_PROJECT_ROOT = Path("/run/media/rrnadesu/work/Programming/Eye_gaze")
DATA_RELATIVE_DIR = (
    Path("dataset")
    / "processed_data"
    / "data_network_training_for_event_method_eva"
)
MODELS_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "result"
MODEL_VERSION = "v0.9.1"


def _resolve_non_strict(path: PathLike) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _source_root_candidates():
    env_source_root = os.environ.get("EYE_GAZE_SOURCE_ROOT")
    candidates = [Path(env_source_root)] if env_source_root else []

    if os.name == "nt":
        candidates.extend([WINDOWS_SOURCE_PROJECT_ROOT, LINUX_SOURCE_PROJECT_ROOT])
    else:
        candidates.extend([LINUX_SOURCE_PROJECT_ROOT, WINDOWS_SOURCE_PROJECT_ROOT])
    return candidates


def _select_source_project_root() -> Path:
    candidates = _source_root_candidates()
    for candidate in candidates:
        data_dir = candidate / DATA_RELATIVE_DIR
        if data_dir.exists():
            return _resolve_non_strict(candidate)

    return _resolve_non_strict(candidates[0])


def _select_data_dir(source_project_root: Path) -> Path:
    env_data_dir = os.environ.get("EYE_GAZE_DATA_DIR")
    if env_data_dir:
        return _resolve_non_strict(env_data_dir)
    return _resolve_non_strict(source_project_root / DATA_RELATIVE_DIR)


SOURCE_PROJECT_ROOT = _select_source_project_root()
DATA_DIR = _select_data_dir(SOURCE_PROJECT_ROOT)


def resolve_path(path: PathLike) -> Path:
    """Return an absolute path, resolving relative input from PROJECT_ROOT."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve(strict=False)
