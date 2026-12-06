"""WDBC dataset loading, schema validation, and optional UCI download utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple, Union
import urllib.request

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.config import get_project_root

UCI_WDBC_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
)
UCI_WDBC_NAMES_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.names"
)

BASE_FEATURE_NAMES = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]

WDBC_FEATURE_COLUMNS = [
    f"{feat}_{stat}"
    for stat in ("mean", "se", "worst")
    for feat in BASE_FEATURE_NAMES
]

EXPECTED_N_SAMPLES = 569
EXPECTED_N_FEATURES = 30
EXPECTED_BENIGN = 357
EXPECTED_MALIGNANT = 212


def validate_wdbc(X: pd.DataFrame, y: pd.Series) -> None:
    """Validate WDBC feature matrix dimensions, nulls, and binary class encoding."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected feature matrix X to be a pandas DataFrame.")
    if not isinstance(y, pd.Series):
        raise TypeError("Expected target vector y to be a pandas Series.")

    if X.shape != (EXPECTED_N_SAMPLES, EXPECTED_N_FEATURES):
        raise ValueError(
            f"Invalid WDBC feature shape {X.shape}; expected ({EXPECTED_N_SAMPLES}, {EXPECTED_N_FEATURES})."
        )
    if y.shape != (EXPECTED_N_SAMPLES,):
        raise ValueError(f"Invalid WDBC target shape {y.shape}; expected ({EXPECTED_N_SAMPLES},).")
    if X.isna().any().any():
        raise ValueError("WDBC feature matrix contains unexpected missing values.")
    if y.isna().any():
        raise ValueError("WDBC target vector contains missing values.")

    unique_labels = set(np.unique(y.to_numpy()).tolist())
    if unique_labels != {0, 1}:
        raise ValueError(f"Expected binary labels {{0, 1}}, got {unique_labels}.")

    n_malignant = int((y == 1).sum())
    n_benign = int((y == 0).sum())
    if n_malignant != EXPECTED_MALIGNANT or n_benign != EXPECTED_BENIGN:
        raise ValueError(
            f"Unexpected class counts: malignant={n_malignant} (expected {EXPECTED_MALIGNANT}), "
            f"benign={n_benign} (expected {EXPECTED_BENIGN})."
        )


def _find_kaggle_wdbc() -> Optional[Path]:
    """Search mounted Kaggle input directories for a local copy of wdbc.data."""
    kaggle_input = Path("/kaggle/input")
    if not kaggle_input.exists():
        return None
    for candidate in kaggle_input.rglob("wdbc.data"):
        if candidate.is_file():
            return candidate
    return None


def _load_from_raw_csv(raw_file: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Parse raw UCI wdbc.data file, drop ID column, and encode M=1, B=0."""
    raw_cols = ["id", "diagnosis", *WDBC_FEATURE_COLUMNS]
    df = pd.read_csv(raw_file, header=None, names=raw_cols)
    if df["diagnosis"].isna().any():
        raise ValueError(f"Missing diagnosis values in {raw_file}.")

    label_map = {"M": 1, "B": 0}
    unknown = set(df["diagnosis"].unique()) - set(label_map)
    if unknown:
        raise ValueError(f"Unexpected diagnosis labels in {raw_file}: {unknown}")

    y = df["diagnosis"].map(label_map).astype(int)
    y.name = "target"
    X = df[WDBC_FEATURE_COLUMNS].astype(float).copy()
    return X, y


def _load_from_sklearn() -> Tuple[pd.DataFrame, pd.Series]:
    """Load WDBC via scikit-learn and flip encoding to 1=malignant, 0=benign."""
    bunch = load_breast_cancer(as_frame=True)
    # In scikit-learn load_breast_cancer: 0 = malignant, 1 = benign.
    # Project protocol requires: 1 = malignant (positive), 0 = benign (negative).
    if list(bunch.target_names) != ["malignant", "benign"]:
        raise ValueError(f"Unexpected sklearn target_names order: {bunch.target_names}")

    X = bunch.data.copy()
    X.columns = WDBC_FEATURE_COLUMNS
    X = X.astype(float)
    y = (1 - bunch.target).astype(int)
    y.name = "target"
    return X, y


def load_wdbc(
    raw_path: Optional[Union[str, Path]] = None,
    prefer_raw: bool = True,
    return_source: bool = False,
) -> Union[Tuple[pd.DataFrame, pd.Series], Tuple[pd.DataFrame, pd.Series, str]]:
    """Load and validate WDBC dataset with consistent encoding (1=malignant, 0=benign).

    Checks `raw_path` (default `data/raw/wdbc.data`), then Kaggle input mounts, and falls
    back cleanly to `sklearn.datasets.load_breast_cancer` if raw CSV is absent.
    """
    root = get_project_root()
    candidate_raw = Path(raw_path) if raw_path else root / "data" / "raw" / "wdbc.data"

    source = "sklearn.datasets.load_breast_cancer"
    if prefer_raw and candidate_raw.is_file():
        X, y = _load_from_raw_csv(candidate_raw)
        source = str(candidate_raw)
    elif prefer_raw and (kaggle_raw := _find_kaggle_wdbc()) is not None:
        X, y = _load_from_raw_csv(kaggle_raw)
        source = str(kaggle_raw)
    else:
        X, y = _load_from_sklearn()

    validate_wdbc(X, y)
    if return_source:
        return X, y, source
    return X, y


def download_wdbc(dest_dir: Optional[Union[str, Path]] = None, timeout: int = 20) -> Tuple[Path, Path]:
    """Download official wdbc.data and wdbc.names files from the UCI repository."""
    root = get_project_root()
    target_dir = Path(dest_dir) if dest_dir else root / "data" / "raw"
    target_dir.mkdir(parents=True, exist_ok=True)

    data_file = target_dir / "wdbc.data"
    names_file = target_dir / "wdbc.names"

    urllib.request.urlretrieve(UCI_WDBC_DATA_URL, data_file)
    urllib.request.urlretrieve(UCI_WDBC_NAMES_URL, names_file)

    X, y = _load_from_raw_csv(data_file)
    validate_wdbc(X, y)
    return data_file, names_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load or download the WDBC dataset.")
    parser.add_argument("--download", action="store_true", help="Download raw files from UCI.")
    args = parser.parse_args()

    if args.download:
        data_path, names_path = download_wdbc()
        print(f"Downloaded WDBC files to: {data_path} and {names_path}")

    X_df, y_s, src = load_wdbc(return_source=True)
    print(f"Loaded WDBC from {src}: X={X_df.shape}, malignant={(y_s == 1).sum()}, benign={(y_s == 0).sum()}")
