"""Explainable AI (XAI) helpers: Permutation Importance, SHAP, LIME, and plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance


def _extract_positive_shap_values(raw_values: Any) -> np.ndarray:
    """Normalize SHAP outputs across explainer versions into a 2D (n_samples, n_features) array."""
    if hasattr(raw_values, "values"):
        arr = np.asarray(raw_values.values)
    elif isinstance(raw_values, list):
        arr = np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0])
    else:
        arr = np.asarray(raw_values)

    if arr.ndim == 3:
        # Shape (n_samples, n_features, n_classes) -> select positive class 1
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr


def compute_permutation_importance(
    fitted_pipeline: Any,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    scoring: str = "roc_auc",
    n_repeats: int = 15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation feature importance on held-out evaluation fold data."""
    result = permutation_importance(
        fitted_pipeline,
        X_eval,
        y_eval,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "feature": list(X_eval.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)
    return df


def compute_shap_importance(
    fitted_pipeline: Any,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
    max_background: int = 50,
    max_explain: int = 50,
    nsamples: int = 100,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Compute global SHAP feature importances using TreeExplainer or KernelExplainer.

    Works on full sklearn Pipelines without data leakage by wrapping `predict_proba`
    when explaining non-tree or multi-step pipelines.
    """
    bg = X_background.sample(
        n=min(max_background, len(X_background)), random_state=random_state
    )
    ex = X_explain.iloc[: min(max_explain, len(X_explain))].copy()
    feature_names = list(ex.columns)

    def predict_pos_fn(data_array: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(data_array, columns=feature_names)
        return fitted_pipeline.predict_proba(df_in)[:, 1]

    explainer = shap.KernelExplainer(predict_pos_fn, bg.to_numpy(dtype=float))
    raw_shap = explainer.shap_values(ex.to_numpy(dtype=float), nsamples=nsamples, silent=True)
    shap_matrix = _extract_positive_shap_values(raw_shap)

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    return importance_df, shap_matrix


def compute_lime_local_explanation(
    fitted_pipeline: Any,
    X_train: pd.DataFrame,
    instance_row: pd.Series,
    num_features: int = 10,
    num_samples: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a local LIME tabular explanation for one breast mass prediction."""
    feature_names = list(X_train.columns)
    explainer = LimeTabularExplainer(
        training_data=X_train.to_numpy(dtype=float),
        feature_names=feature_names,
        class_names=["Benign (0)", "Malignant (1)"],
        mode="classification",
        random_state=random_state,
    )

    def predict_fn(arr: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(arr, columns=feature_names)
        return fitted_pipeline.predict_proba(df_in)

    exp = explainer.explain_instance(
        data_row=instance_row.to_numpy(dtype=float),
        predict_fn=predict_fn,
        num_features=num_features,
        num_samples=num_samples,
    )
    rows = [
        {"feature_condition": feat_cond, "weight": float(weight)}
        for feat_cond, weight in exp.as_list(label=1)
    ]
    return pd.DataFrame(rows)


def plot_feature_importance(
    importance_df: pd.DataFrame,
    value_col: str,
    title: str,
    output_path: Union[str, Path],
    label_col: str = "feature",
    top_k: int = 15,
) -> Path:
    """Save a horizontal bar plot of the top-k most influential WDBC features."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    top_df = importance_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(top_df))))
    ax.barh(top_df[label_col], top_df[value_col], color="#2b6cb0", edgecolor="#1a365d")
    ax.set_xlabel(value_col.replace("_", " ").title())
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
