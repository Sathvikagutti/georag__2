"""Project directory layout.

All paths are derived from the location of this file, so the project can be
moved or cloned anywhere without editing constants.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# src/georag/paths.py -> src/georag -> src -> <project root>
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIGS_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = PROJECT_ROOT / "predictions"
MAPS_DIR = PROJECT_ROOT / "maps"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = RESULTS_DIR / "logs"

MODEL_KEYS = ("mts", "dla_lvit", "swin_transformer", "prithvi")

# Human-readable names used in reports / plots.
MODEL_DISPLAY = {
    "mts": "Multi-Temporal Swin (MTS)",
    "dla_lvit": "Dual-Level Attention LViT (DLA-LViT)",
    "swin_transformer": "Swin Transformer",
    "prithvi": "Prithvi-EO 2.0",
}


def ensure_dirs() -> None:
    """Create the required output tree. Never touches input data."""
    for base in (MODELS_DIR, CONFIGS_DIR, RESULTS_DIR, PREDICTIONS_DIR,
                 MAPS_DIR, REPORTS_DIR, LOGS_DIR):
        base.mkdir(parents=True, exist_ok=True)
    for key in MODEL_KEYS:
        (MODELS_DIR / key).mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / key).mkdir(parents=True, exist_ok=True)
        (PREDICTIONS_DIR / key).mkdir(parents=True, exist_ok=True)
        (MAPS_DIR / key).mkdir(parents=True, exist_ok=True)


def bootstrap_import_path() -> None:
    """Make ``import georag`` and ``import models.<x>.model`` work.

    Scripts live in ``src/`` and are executed as ``python src/<name>.py``, so
    both ``src`` and the project root must be importable.
    """
    for p in (str(SRC_DIR), str(PROJECT_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def rel(path: Path | str) -> str:
    """Render a path relative to the project root when possible."""
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def set_deterministic_env(seed: int = 42) -> None:
    """Env vars that must exist *before* CUDA context creation."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
