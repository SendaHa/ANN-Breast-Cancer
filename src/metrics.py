"""Classification metrics for binary breast cancer prediction (1=malignant, 0=benign)."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

PRIMARY_METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc",
    "mcc",
]


def compute_classification_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_prob: Optional[Iterable[float]] = None,
    pos_label: int = 1,
) -> Dict[str, float]:
    """Compute required medical binary classification metrics with malignant=1 as positive."""
    y_true_arr = np.asarray(list(y_true), dtype=int)
    y_pred_arr = np.asarray(list(y_pred), dtype=int)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true_arr.shape}, y_pred={y_pred_arr.shape}")

    neg_label = 0 if pos_label == 1 else 1
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[neg_label, pos_label])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    precision = float(precision_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0))
    mcc = float(matthews_corrcoef(y_true_arr, y_pred_arr))

    roc_auc = float("nan")
    pr_auc = float("nan")
    if y_prob is not None:
        y_prob_arr = np.asarray(list(y_prob), dtype=float)
        if y_prob_arr.shape != y_true_arr.shape:
            raise ValueError(f"Shape mismatch: y_true={y_true_arr.shape}, y_prob={y_prob_arr.shape}")
        if len(np.unique(y_true_arr)) == 2:
            roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
            pr_auc = float(average_precision_score(y_true_arr, y_prob_arr, pos_label=pos_label))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mcc": mcc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def summarize_fold_metrics(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Return mean and standard deviation across folds for all primary metrics."""
    rows = []
    for metric in PRIMARY_METRIC_COLUMNS:
        if metric not in fold_df.columns:
            continue
        vals = fold_df[metric].dropna().to_numpy(dtype=float)
        mean_val = float(np.mean(vals)) if len(vals) else float("nan")
        std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(
            {
                "metric": metric,
                "mean": mean_val,
                "std": std_val,
                "mean_pm_std": f"{mean_val:.4f} ± {std_val:.4f}",
            }
        )
    return pd.DataFrame(rows)
