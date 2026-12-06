"""Tests for classification metrics and paired statistical comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.compare import mcnemar_comparison, wilcoxon_comparison
from src.metrics import compute_classification_metrics, summarize_fold_metrics


def test_classification_metrics_exact_values() -> None:
    # 2 TN, 1 FP, 1 FN, 2 TP
    y_true = [0, 0, 0, 1, 1, 1]
    y_pred = [0, 0, 1, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.6, 0.4, 0.8, 0.9]

    m = compute_classification_metrics(y_true, y_pred, y_prob, pos_label=1)
    assert m["tn"] == 2 and m["fp"] == 1 and m["fn"] == 1 and m["tp"] == 2
    assert np.isclose(m["accuracy"], 4 / 6)
    assert np.isclose(m["precision"], 2 / 3)
    assert np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["specificity"], 2 / 3)
    assert np.isclose(m["f1"], 2 / 3)
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert 0.0 <= m["pr_auc"] <= 1.0
    assert np.isclose(m["mcc"], 1 / 3)


def test_summarize_fold_metrics() -> None:
    df = pd.DataFrame(
        [
            {"accuracy": 0.90, "precision": 0.88, "recall": 0.92, "specificity": 0.89, "f1": 0.90, "roc_auc": 0.95, "pr_auc": 0.94, "mcc": 0.80},
            {"accuracy": 0.94, "precision": 0.92, "recall": 0.96, "specificity": 0.93, "f1": 0.94, "roc_auc": 0.97, "pr_auc": 0.96, "mcc": 0.88},
        ]
    )
    summary = summarize_fold_metrics(df)
    acc_row = summary[summary["metric"] == "accuracy"].iloc[0]
    assert np.isclose(acc_row["mean"], 0.92)
    assert "±" in acc_row["mean_pm_std"]


def test_wilcoxon_and_mcnemar_edge_and_standard_cases() -> None:
    w_same = wilcoxon_comparison([0.9, 0.91, 0.92, 0.93, 0.94], [0.9, 0.91, 0.92, 0.93, 0.94])
    assert w_same["p_value"] == 1.0
    assert not w_same["significant"]

    w_diff = wilcoxon_comparison([0.80, 0.81, 0.82, 0.83, 0.84], [0.90, 0.91, 0.92, 0.93, 0.94])
    assert w_diff["mean_diff_b_minus_a"] > 0

    y_true = np.array([0] * 30 + [1] * 30)
    pred_a = y_true.copy()
    pred_b = y_true.copy()
    pred_a[:12] = 1  # 12 errors only in A
    mc_exact = mcnemar_comparison(y_true, pred_a, pred_b, "A", "B")
    assert mc_exact["discordant_pairs"] == 12
    assert mc_exact["significant"]
    assert mc_exact["p_value"] < 0.05
