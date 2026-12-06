"""Model robustness and stability analysis: noise, missing values, and sample-size curves."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import set_global_seed
from src.metrics import compute_classification_metrics
from src.splits import iter_outer_folds


def _score_predictions(
    estimator: Any, X_test: pd.DataFrame, y_test: pd.Series
) -> Dict[str, float]:
    """Compute primary metrics for robustness experiments."""
    y_pred = np.asarray(estimator.predict(X_test), dtype=int)
    y_prob = (
        estimator.predict_proba(X_test)[:, 1]
        if hasattr(estimator, "predict_proba")
        else y_pred.astype(float)
    )
    return compute_classification_metrics(y_test.to_numpy(), y_pred, y_prob=y_prob, pos_label=1)


def evaluate_noise_robustness(
    model_pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    noise_levels: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.3),
    folds_path: Optional[str] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Inject feature-scaled Gaussian noise into outer test folds to measure robustness."""
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(random_state)

    for fold_id, train_idx, test_idx in iter_outer_folds(X, y, folds_path=folds_path):
        set_global_seed(random_state + fold_id)
        X_train = X.iloc[train_idx].copy()
        y_train = y.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_test = y.iloc[test_idx].copy()

        # Fit strictly on clean training fold; scale noise by training-fold feature std.
        estimator = clone(model_pipeline)
        estimator.fit(X_train, y_train)
        feature_stds = X_train.std(axis=0).replace(0.0, 1.0).to_numpy(dtype=float)

        for sigma in noise_levels:
            X_noisy = X_test.copy()
            if sigma > 0.0:
                noise = rng.normal(0.0, 1.0, size=X_test.shape) * feature_stds * float(sigma)
                X_noisy = pd.DataFrame(
                    X_test.to_numpy(dtype=float) + noise,
                    columns=X_test.columns,
                    index=X_test.index,
                )
            m = _score_predictions(estimator, X_noisy, y_test)
            rows.append({"perturbation": "gaussian_noise", "level": float(sigma), "fold": fold_id, **m})

    return pd.DataFrame(rows)


def evaluate_missingness_robustness(
    model_pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    missing_rates: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.3),
    folds_path: Optional[str] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Simulate MCAR missing entries on outer test folds; pipeline imputer handles imputation."""
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(random_state)

    for fold_id, train_idx, test_idx in iter_outer_folds(X, y, folds_path=folds_path):
        set_global_seed(random_state + fold_id)
        X_train = X.iloc[train_idx].copy()
        y_train = y.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_test = y.iloc[test_idx].copy()

        estimator = clone(model_pipeline)
        estimator.fit(X_train, y_train)

        for rate in missing_rates:
            X_masked = X_test.copy()
            if rate > 0.0:
                mask = rng.random(X_test.shape) < float(rate)
                arr = X_test.to_numpy(dtype=float).copy()
                arr[mask] = np.nan
                X_masked = pd.DataFrame(arr, columns=X_test.columns, index=X_test.index)
            m = _score_predictions(estimator, X_masked, y_test)
            rows.append({"perturbation": "missing_values", "level": float(rate), "fold": fold_id, **m})

    return pd.DataFrame(rows)


def evaluate_training_size_sensitivity(
    model_pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    train_fractions: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
    folds_path: Optional[str] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Train on stratified subsets of each outer training fold and evaluate on full outer test fold."""
    rows: List[Dict[str, Any]] = []

    for fold_id, train_idx, test_idx in iter_outer_folds(X, y, folds_path=folds_path):
        X_train_full = X.iloc[train_idx].copy()
        y_train_full = y.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_test = y.iloc[test_idx].copy()

        for frac in train_fractions:
            set_global_seed(random_state + fold_id)
            if frac >= 1.0:
                X_sub, y_sub = X_train_full, y_train_full
            else:
                splitter = StratifiedShuffleSplit(
                    n_splits=1, train_size=float(frac), random_state=random_state + fold_id
                )
                sub_idx, _ = next(splitter.split(X_train_full, y_train_full))
                X_sub = X_train_full.iloc[sub_idx]
                y_sub = y_train_full.iloc[sub_idx]

            estimator = clone(model_pipeline)
            estimator.fit(X_sub, y_sub)
            m = _score_predictions(estimator, X_test, y_test)
            rows.append(
                {
                    "perturbation": "train_fraction",
                    "level": float(frac),
                    "n_train_samples": int(len(X_sub)),
                    "fold": fold_id,
                    **m,
                }
            )

    return pd.DataFrame(rows)


def summarize_robustness(robustness_df: pd.DataFrame, metric: str = "roc_auc") -> pd.DataFrame:
    """Aggregate mean, std, and retention ratio relative to level 0 across outer folds."""
    summary = (
        robustness_df.groupby(["perturbation", "level"])[metric]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
        .sort_values(["perturbation", "level"])
    )
    return summary
