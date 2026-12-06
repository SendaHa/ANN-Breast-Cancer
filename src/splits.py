"""Reproducible shared Stratified K-Fold persistence and inner CV utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import get_project_root, load_config, resolve_path


def _validate_folds_payload(payload: Dict[str, Any], n_samples: int, expected_splits: Optional[int] = None) -> None:
    """Validate structure, index coverage, and zero train/test overlap in loaded folds."""
    folds = payload.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("Invalid folds file: 'folds' list is missing or empty.")

    if expected_splits is not None and len(folds) != expected_splits:
        raise ValueError(
            f"Folds file has {len(folds)} splits, expected {expected_splits}."
        )

    seen_test_indices: List[int] = []
    all_expected = set(range(n_samples))

    for idx, fold in enumerate(folds):
        train_idx = fold.get("train_idx", [])
        test_idx = fold.get("test_idx", [])
        if set(train_idx) & set(test_idx):
            raise ValueError(f"Data leakage detected in fold {idx}: train and test indices overlap.")
        if set(train_idx) | set(test_idx) != all_expected:
            raise ValueError(f"Fold {idx} does not partition all {n_samples} samples.")
        seen_test_indices.extend(test_idx)

    if len(seen_test_indices) != n_samples or set(seen_test_indices) != all_expected:
        raise ValueError("Outer test folds do not form an exact partition of all samples.")


def get_or_create_outer_folds(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    folds_path: Optional[Union[str, Path]] = None,
    n_splits: Optional[int] = None,
    random_state: Optional[int] = None,
) -> Dict[str, Any]:
    """Load shared outer folds from disk if present; otherwise create and save them once.

    Existing shared folds are never silently regenerated so every team member evaluates
    on the exact same test partitions.
    """
    cfg = load_config()
    root = Path(cfg["_project_root"])
    target_path = (
        Path(folds_path)
        if folds_path is not None
        else resolve_path(cfg["paths"]["folds_file"], project_root=root)
    )
    splits = n_splits or int(cfg["reproducibility"]["outer_cv_splits"])
    seed = int(cfg["reproducibility"]["random_seed"]) if random_state is None else int(random_state)

    y_arr = np.asarray(y, dtype=int)
    n_samples = len(y_arr)
    if len(X) != n_samples:
        raise ValueError(f"X ({len(X)}) and y ({n_samples}) must have equal length.")

    if target_path.is_file():
        with target_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        _validate_folds_payload(payload, n_samples=n_samples, expected_splits=n_splits)
        return payload

    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    folds_list: List[Dict[str, Any]] = []
    for fold_id, (train_idx, test_idx) in enumerate(skf.split(np.zeros(n_samples), y_arr)):
        folds_list.append(
            {
                "fold": fold_id,
                "train_idx": train_idx.tolist(),
                "test_idx": test_idx.tolist(),
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "train_malignant": int(y_arr[train_idx].sum()),
                "test_malignant": int(y_arr[test_idx].sum()),
            }
        )

    payload = {
        "n_samples": n_samples,
        "n_splits": splits,
        "random_state": seed,
        "positive_label": int(cfg["dataset"]["positive_label"]),
        "folds": folds_list,
    }
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def iter_outer_folds(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    folds_path: Optional[Union[str, Path]] = None,
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yield (fold_id, train_idx, test_idx) from the shared outer folds file."""
    payload = get_or_create_outer_folds(X, y, folds_path=folds_path)
    for fold in payload["folds"]:
        yield (
            int(fold["fold"]),
            np.asarray(fold["train_idx"], dtype=int),
            np.asarray(fold["test_idx"], dtype=int),
        )


def get_inner_cv(
    n_splits: Optional[int] = None,
    random_state: Optional[int] = None,
) -> StratifiedKFold:
    """Return a reproducible StratifiedKFold splitter for inner hyperparameter tuning."""
    cfg = load_config()
    splits = n_splits or int(cfg["reproducibility"]["inner_cv_splits"])
    seed = int(cfg["reproducibility"]["random_seed"]) if random_state is None else int(random_state)
    return StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
