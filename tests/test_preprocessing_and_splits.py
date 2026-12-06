"""Tests for leak-free preprocessing and immutable shared Stratified K-Fold splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_wdbc
from src.preprocessing import (
    build_preprocessor,
    compute_balanced_class_weights,
    compute_pos_weight,
)
from src.splits import get_inner_cv, get_or_create_outer_folds, iter_outer_folds


def test_preprocessor_handles_missing_and_scales_zero_mean() -> None:
    X, _ = load_wdbc()
    X_train = X.iloc[:400].copy()
    X_test = X.iloc[400:].copy()
    X_test.iloc[0, 0] = np.nan

    prep = build_preprocessor(scale=True, scaler_type="standard")
    X_tr_scaled = prep.fit_transform(X_train)
    X_te_scaled = prep.transform(X_test)

    assert np.allclose(X_tr_scaled.mean(axis=0), 0.0, atol=1e-6)
    assert not np.isnan(X_te_scaled).any()


def test_class_weights_and_pos_weight() -> None:
    y = np.array([0, 0, 0, 0, 1, 1])
    weights = compute_balanced_class_weights(y)
    assert weights[1] > weights[0]
    assert np.isclose(compute_pos_weight(y), 2.0)


def test_shared_folds_created_once_and_never_regenerated(tmp_path: Path) -> None:
    X, y = load_wdbc()
    folds_file = tmp_path / "folds.json"

    payload1 = get_or_create_outer_folds(X, y, folds_path=folds_file, n_splits=5, random_state=42)
    assert folds_file.is_file()
    assert payload1["n_splits"] == 5

    # Inject marker into saved file to prove a second call loads existing file rather than overwriting it
    payload1["custom_marker"] = "preserve_existing_folds"
    folds_file.write_text(json.dumps(payload1), encoding="utf-8")

    payload2 = get_or_create_outer_folds(X, y, folds_path=folds_file, n_splits=5, random_state=999)
    assert payload2.get("custom_marker") == "preserve_existing_folds"
    assert payload2["random_state"] == 42

    test_coverage = []
    for _, tr_idx, te_idx in iter_outer_folds(X, y, folds_path=folds_file):
        assert len(set(tr_idx) & set(te_idx)) == 0
        test_coverage.extend(te_idx.tolist())
    assert sorted(test_coverage) == list(range(len(X)))


def test_inner_cv_is_reproducible() -> None:
    X, y = load_wdbc()
    cv1 = list(get_inner_cv(n_splits=3, random_state=42).split(X, y))
    cv2 = list(get_inner_cv(n_splits=3, random_state=42).split(X, y))
    for (tr1, te1), (tr2, te2) in zip(cv1, cv2):
        assert np.array_equal(tr1, tr2)
        assert np.array_equal(te1, te2)
