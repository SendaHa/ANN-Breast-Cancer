"""Statistical hypothesis tests for paired model comparisons across identical test folds."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, wilcoxon


def wilcoxon_comparison(
    scores_a: Iterable[float],
    scores_b: Iterable[float],
    model_a_name: str = "Model A",
    model_b_name: str = "Model B",
    metric_name: str = "roc_auc",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compare per-fold metrics on identical outer folds using the Wilcoxon signed-rank test."""
    arr_a = np.asarray(list(scores_a), dtype=float)
    arr_b = np.asarray(list(scores_b), dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Fold score arrays must match in shape: {arr_a.shape} vs {arr_b.shape}")

    diffs = arr_b - arr_a
    mean_diff = float(np.mean(diffs))

    if np.allclose(diffs, 0.0):
        return {
            "test": "Wilcoxon signed-rank",
            "metric": metric_name,
            "model_a": model_a_name,
            "model_b": model_b_name,
            "n_folds": int(len(arr_a)),
            "mean_a": float(np.mean(arr_a)),
            "mean_b": float(np.mean(arr_b)),
            "mean_diff_b_minus_a": 0.0,
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "interpretation": (
                f"No difference observed between {model_a_name} and {model_b_name} on {metric_name} (p=1.0000)."
            ),
        }

    res = wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
    stat = float(res.statistic)
    p_val = float(res.pvalue)
    significant = bool(p_val < alpha)
    direction = (
        f"{model_b_name} outperforms {model_a_name}"
        if mean_diff > 0
        else f"{model_a_name} outperforms {model_b_name}"
    )
    interp = (
        f"Statistically significant difference on {metric_name} (p={p_val:.4f} < {alpha}): {direction}."
        if significant
        else f"No statistically significant difference on {metric_name} at alpha={alpha} (p={p_val:.4f})."
    )

    return {
        "test": "Wilcoxon signed-rank",
        "metric": metric_name,
        "model_a": model_a_name,
        "model_b": model_b_name,
        "n_folds": int(len(arr_a)),
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "mean_diff_b_minus_a": mean_diff,
        "statistic": stat,
        "p_value": p_val,
        "significant": significant,
        "interpretation": interp,
    }


def mcnemar_comparison(
    y_true: Iterable[int],
    y_pred_a: Iterable[int],
    y_pred_b: Iterable[int],
    model_a_name: str = "Model A",
    model_b_name: str = "Model B",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compare paired out-of-fold predictions using McNemar's test.

    Uses exact two-sided binomial test when discordant predictions (n01 + n10) < 25,
    and continuity-corrected chi-squared McNemar test otherwise.
    """
    yt = np.asarray(list(y_true), dtype=int)
    pa = np.asarray(list(y_pred_a), dtype=int)
    pb = np.asarray(list(y_pred_b), dtype=int)
    if not (yt.shape == pa.shape == pb.shape):
        raise ValueError("y_true, y_pred_a, and y_pred_b must have identical shapes.")

    correct_a = pa == yt
    correct_b = pb == yt

    n_both_correct = int(np.sum(correct_a & correct_b))
    n_a_only = int(np.sum(correct_a & ~correct_b))
    n_b_only = int(np.sum(~correct_a & correct_b))
    n_both_wrong = int(np.sum(~correct_a & ~correct_b))

    discordant = n_a_only + n_b_only
    if discordant == 0:
        return {
            "test": "McNemar (exact)",
            "model_a": model_a_name,
            "model_b": model_b_name,
            "both_correct": n_both_correct,
            "a_only_correct": n_a_only,
            "b_only_correct": n_b_only,
            "both_wrong": n_both_wrong,
            "discordant_pairs": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "interpretation": (
                f"{model_a_name} and {model_b_name} made identical predictions on all {len(yt)} samples (p=1.0000)."
            ),
        }

    if discordant < 25:
        method = "McNemar (exact binomial)"
        stat = float(min(n_a_only, n_b_only))
        p_val = float(binomtest(k=min(n_a_only, n_b_only), n=discordant, p=0.5, alternative="two-sided").pvalue)
    else:
        method = "McNemar (chi2 continuity-corrected)"
        stat = float(((abs(n_a_only - n_b_only) - 1.0) ** 2) / discordant)
        p_val = float(chi2.sf(stat, df=1))

    significant = bool(p_val < alpha)
    if significant:
        winner = model_b_name if n_b_only > n_a_only else model_a_name
        interp = (
            f"Statistically significant difference in error rates ({method}, p={p_val:.4f} < {alpha}): "
            f"{winner} corrects more discordant errors ({n_a_only} vs {n_b_only})."
        )
    else:
        interp = (
            f"No statistically significant difference in prediction errors ({method}, p={p_val:.4f}, "
            f"discordant={n_a_only} vs {n_b_only})."
        )

    return {
        "test": method,
        "model_a": model_a_name,
        "model_b": model_b_name,
        "both_correct": n_both_correct,
        "a_only_correct": n_a_only,
        "b_only_correct": n_b_only,
        "both_wrong": n_both_wrong,
        "discordant_pairs": discordant,
        "statistic": stat,
        "p_value": p_val,
        "significant": significant,
        "interpretation": interp,
    }


def compare_two_experiments(
    exp_a_folds: pd.DataFrame,
    exp_b_folds: pd.DataFrame,
    exp_a_oof: Optional[pd.DataFrame] = None,
    exp_b_oof: Optional[pd.DataFrame] = None,
    metrics: Tuple[str, ...] = ("accuracy", "f1", "roc_auc", "mcc"),
) -> Dict[str, Any]:
    """Run paired Wilcoxon across folds and McNemar on aligned OOF predictions."""
    merged = pd.merge(
        exp_a_folds,
        exp_b_folds,
        on="fold",
        suffixes=("_a", "_b"),
    ).sort_values("fold")
    name_a = str(exp_a_folds["experiment_id"].iloc[0])
    name_b = str(exp_b_folds["experiment_id"].iloc[0])

    wilcoxon_rows: List[Dict[str, Any]] = []
    for metric in metrics:
        col_a, col_b = f"{metric}_a", f"{metric}_b"
        if col_a in merged.columns and col_b in merged.columns:
            wilcoxon_rows.append(
                wilcoxon_comparison(
                    merged[col_a],
                    merged[col_b],
                    model_a_name=name_a,
                    model_b_name=name_b,
                    metric_name=metric,
                )
            )

    mcnemar_result: Optional[Dict[str, Any]] = None
    if exp_a_oof is not None and exp_b_oof is not None:
        oof_merged = pd.merge(
            exp_a_oof,
            exp_b_oof,
            on="sample_index",
            suffixes=("_a", "_b"),
        ).sort_values("sample_index")
        mcnemar_result = mcnemar_comparison(
            y_true=oof_merged["y_true_a"],
            y_pred_a=oof_merged["y_pred_a"],
            y_pred_b=oof_merged["y_pred_b"],
            model_a_name=name_a,
            model_b_name=name_b,
        )

    return {
        "wilcoxon": pd.DataFrame(wilcoxon_rows),
        "mcnemar": mcnemar_result,
    }


def load_experiment_outputs(experiment_id: str, tables_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load saved per-fold metrics and OOF predictions for an experiment ID."""
    folds_df = pd.read_csv(tables_dir / f"{experiment_id}_folds.csv")
    oof_df = pd.read_csv(tables_dir / f"{experiment_id}_oof.csv")
    return folds_df, oof_df
