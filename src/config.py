"""Configuration, environment detection, path resolution, and reproducibility helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

try:
    import torch
except ImportError:  # pragma: no cover - optional at import time
    torch = None  # type: ignore[assignment]


def is_kaggle() -> bool:
    """Return True when executing inside a Kaggle Notebook environment."""
    return bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or Path("/kaggle/working").exists()
    )


def get_project_root(start_path: Optional[Path | str] = None) -> Path:
    """Locate the repository root by walking upward for configs/project_config.yaml."""
    if start_path is not None:
        current = Path(start_path).resolve()
    else:
        current = Path(__file__).resolve().parent

    if current.is_file():
        current = current.parent

    for candidate in (current, *current.parents):
        if (candidate / "configs" / "project_config.yaml").is_file():
            return candidate

    kaggle_repo = Path("/kaggle/working/ANN-Breast-Cancer-Research")
    if (kaggle_repo / "configs" / "project_config.yaml").is_file():
        return kaggle_repo

    return Path(__file__).resolve().parent.parent


def load_config(config_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load the YAML configuration file and attach resolved directory paths."""
    root = get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "project_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as fh:
        config: Dict[str, Any] = yaml.safe_load(fh)

    config["_project_root"] = str(root)
    return config


def resolve_path(relative_or_abs: str | Path, project_root: Optional[Path] = None) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    root = project_root or get_project_root()
    return (root / path).resolve()


def ensure_project_dirs(project_root: Optional[Path] = None) -> Dict[str, Path]:
    """Ensure all standard output and data directories exist and return their paths."""
    root = project_root or get_project_root()
    dirs = {
        "data_raw": root / "data" / "raw",
        "data_processed": root / "data" / "processed",
        "results": root / "results",
        "figures": root / "results" / "figures",
        "tables": root / "results" / "tables",
        "logs": root / "results" / "logs",
        "reports_figures": root / "reports" / "figures",
        "experiments_configs": root / "experiments" / "configs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def set_global_seed(seed: int = 42, deterministic_torch: bool = True) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
