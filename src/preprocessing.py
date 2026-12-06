"""Leak-free preprocessing pipelines and class imbalance utilities."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.utils.class_weight import compute_class_weight


def build_preprocessor(
    scale: bool = True,
    scaler_type: str = "standard",
    imputer_strategy: str = "median",
) -> Pipeline:
    """Create a leak-free numeric preprocessing pipeline fitted only on training folds."""
    steps = [("imputer", SimpleImputer(strategy=imputer_strategy))]
    if scale:
        if scaler_type == "standard":
            steps.append(("scaler", StandardScaler()))
        elif scaler_type == "robust":
            steps.append(("scaler", RobustScaler()))
        else:
            raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Choose 'standard' or 'robust'.")
    return Pipeline(steps=steps)


def build_sampler(imbalance_strategy: Optional[str], random_state: int = 42) -> Any:
    """Return an imblearn resampling transformer or None if disabled."""
    if imbalance_strategy is None or imbalance_strategy == "none":
        return None
    if imbalance_strategy == "smote":
        return SMOTE(random_state=random_state)
    if imbalance_strategy == "random_oversample":
        return RandomOverSampler(random_state=random_state)
    raise ValueError(
        f"Unsupported imbalance_strategy '{imbalance_strategy}'. "
        "Choose None, 'smote', or 'random_oversample'."
    )


def make_model_pipeline(
    estimator: Any,
    scale: bool = True,
    scaler_type: str = "standard",
    imputer_strategy: str = "median",
    imbalance_strategy: Optional[str] = None,
    random_state: int = 42,
) -> Pipeline | ImbPipeline:
    """Assemble preprocessing, optional training-fold resampling, and classifier into one pipeline."""
    steps = [("imputer", SimpleImputer(strategy=imputer_strategy))]
    if scale:
        if scaler_type == "standard":
            steps.append(("scaler", StandardScaler()))
        elif scaler_type == "robust":
            steps.append(("scaler", RobustScaler()))
        else:
            raise ValueError(f"Unsupported scaler_type '{scaler_type}'.")

    sampler = build_sampler(imbalance_strategy, random_state=random_state)
    if sampler is not None:
        steps.append(("sampler", sampler))
        steps.append(("model", estimator))
        return ImbPipeline(steps=steps)

    steps.append(("model", estimator))
    return Pipeline(steps=steps)


def compute_balanced_class_weights(y: np.ndarray) -> Dict[int, float]:
    """Compute balanced binary class weights {0: w0, 1: w1} from training labels only."""
    y_arr = np.asarray(y, dtype=int)
    classes = np.array([0, 1], dtype=int)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def compute_pos_weight(y: np.ndarray) -> float:
    """Compute positive-class weight (n_neg / n_pos) for weighted BCE loss on training folds."""
    y_arr = np.asarray(y, dtype=int)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        raise ValueError("Cannot compute pos_weight when training fold has zero positive samples.")
    return float(n_neg / n_pos)
