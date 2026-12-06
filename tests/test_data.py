"""Tests for WDBC dataset loading, schema validation, and binary label encoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

from src.data import (
    EXPECTED_BENIGN,
    EXPECTED_MALIGNANT,
    EXPECTED_N_FEATURES,
    EXPECTED_N_SAMPLES,
    WDBC_FEATURE_COLUMNS,
    load_wdbc,
    validate_wdbc,
)


def test_wdbc_dimensions_and_encoding() -> None:
    X, y = load_wdbc()
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert X.shape == (EXPECTED_N_SAMPLES, EXPECTED_N_FEATURES)
    assert list(X.columns) == WDBC_FEATURE_COLUMNS
    assert not X.isna().any().any()
    assert set(y.unique()) == {0, 1}
    assert int((y == 1).sum()) == EXPECTED_MALIGNANT
    assert int((y == 0).sum()) == EXPECTED_BENIGN


def test_sklearn_fallback_inverts_target_to_malignant_one() -> None:
    raw_sklearn = load_breast_cancer(as_frame=True)
    # In raw sklearn: 0=malignant (212), 1=benign (357)
    assert int((raw_sklearn.target == 0).sum()) == EXPECTED_MALIGNANT

    X, y, src = load_wdbc(prefer_raw=False, return_source=True)
    assert src == "sklearn.datasets.load_breast_cancer"
    assert int((y == 1).sum()) == EXPECTED_MALIGNANT
    assert int((y == 0).sum()) == EXPECTED_BENIGN
    # Verify exact row-by-row alignment with sklearn inverted target
    assert np.array_equal(y.to_numpy(), (1 - raw_sklearn.target).to_numpy())


def test_raw_csv_loader(tmp_path: Path) -> None:
    X_ref, y_ref = load_wdbc(prefer_raw=False)
    labels = y_ref.map({1: "M", 0: "B"})
    raw_df = pd.concat(
        [pd.Series(np.arange(1000, 1000 + len(X_ref)), name="id"), labels.rename("diagnosis"), X_ref],
        axis=1,
    )
    raw_file = tmp_path / "wdbc.data"
    raw_df.to_csv(raw_file, header=False, index=False)

    X_loaded, y_loaded, src = load_wdbc(raw_path=raw_file, prefer_raw=True, return_source=True)
    assert src == str(raw_file)
    assert X_loaded.shape == (EXPECTED_N_SAMPLES, EXPECTED_N_FEATURES)
    assert np.array_equal(y_loaded.to_numpy(), y_ref.to_numpy())
    assert np.allclose(X_loaded.to_numpy(), X_ref.to_numpy())


def test_validate_wdbc_rejects_bad_dimensions() -> None:
    X, y = load_wdbc()
    with pytest.raises(ValueError, match="Invalid WDBC feature shape"):
        validate_wdbc(X.iloc[:100], y.iloc[:100])
