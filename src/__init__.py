"""Shared infrastructure for the WDBC ANN & Ensemble Learning research project."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "1.0.0"

_EXPORTS = {
    "ensure_project_dirs": ("src.config", "ensure_project_dirs"),
    "get_project_root": ("src.config", "get_project_root"),
    "is_kaggle": ("src.config", "is_kaggle"),
    "load_config": ("src.config", "load_config"),
    "set_global_seed": ("src.config", "set_global_seed"),
    "load_wdbc": ("src.data", "load_wdbc"),
    "evaluate_model": ("src.evaluate", "evaluate_model"),
    "compute_classification_metrics": ("src.metrics", "compute_classification_metrics"),
    "summarize_fold_metrics": ("src.metrics", "summarize_fold_metrics"),
    "get_inner_cv": ("src.splits", "get_inner_cv"),
    "get_or_create_outer_folds": ("src.splits", "get_or_create_outer_folds"),
    "iter_outer_folds": ("src.splits", "iter_outer_folds"),
}

__all__ = ["__version__", *_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    """Lazily resolve top-level package exports to keep CLI module runs warning-free."""
    if name not in _EXPORTS:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
