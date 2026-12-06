"""Shared utilities for running, summarizing, and plotting member V0/V1/V2 experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix

from src.compare import compare_two_experiments
from src.config import ensure_project_dirs, get_project_root


def load_experiment_config(config_filename: str) -> Dict[str, Any]:
    """Load a member YAML experiment configuration from experiments/configs/."""
    root = get_project_root()
    cfg_path = root / "experiments" / "configs" / config_filename
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def save_member_summary_table(
    results_list: Sequence[Dict[str, Any]],
    member_slug: str,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Create a tidy V0/V1/V2 comparison table for one member and export it to CSV."""
    root = get_project_root()
    tables_dir = output_dir or ensure_project_dirs(root)["tables"]
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for res in results_list:
        meta = res["metadata"]
        smap = res["summary_map"]
        row: Dict[str, Any] = {
            "experiment_id": meta["experiment_id"],
            "member": meta["member"],
            "version": meta["version"],
            "model_name": meta["model_name"],
        }
        for metric_name, stats in smap.items():
            row[f"{metric_name}_mean"] = round(stats["mean"], 4)
            row[f"{metric_name}_std"] = round(stats["std"], 4)
            row[metric_name] = f"{stats['mean']:.4f} ± {stats['std']:.4f}"
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(tables_dir / f"{member_slug}_comparison.csv", index=False)
    return df


def plot_member_comparison(
    results_list: Sequence[Dict[str, Any]],
    member_slug: str,
    title: str,
    metrics: Sequence[str] = ("accuracy", "recall", "f1", "roc_auc", "mcc"),
    figures_dir: Optional[Path] = None,
) -> Path:
    """Plot bar comparison with error bars across V0, V1, and V2 for a member."""
    root = get_project_root()
    fig_dir = figures_dir or ensure_project_dirs(root)["figures"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_rows: List[Dict[str, Any]] = []
    for res in results_list:
        label = f"{res['metadata']['version']}: {res['metadata']['model_name']}"
        for metric in metrics:
            stats = res["summary_map"].get(metric)
            if stats:
                plot_rows.append(
                    {
                        "Model": label,
                        "Metric": metric.upper(),
                        "Mean": stats["mean"],
                        "Std": stats["std"],
                    }
                )

    df = pd.DataFrame(plot_rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=df, x="Metric", y="Mean", hue="Model", ax=ax, palette="Set2")
    ax.set_ylim(max(0.0, float(df["Mean"].min()) - 0.08), 1.02)
    ax.set_title(title)
    ax.set_ylabel("5-Fold Outer CV Mean Score")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()

    out_path = fig_dir / f"{member_slug}_metrics_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_and_confusion(
    results_list: Sequence[Dict[str, Any]],
    member_slug: str,
    figures_dir: Optional[Path] = None,
) -> Path:
    """Plot overlaid OOF ROC curves and the best model's aggregated confusion matrix."""
    root = get_project_root()
    fig_dir = figures_dir or ensure_project_dirs(root)["figures"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    best_res = max(
        results_list,
        key=lambda r: r["summary_map"].get("roc_auc", {}).get("mean", 0.0),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for res in results_list:
        oof = res["oof_predictions"]
        label = f"{res['metadata']['version']} ({res['metadata']['model_name']})"
        RocCurveDisplay.from_predictions(
            oof["y_true"], oof["y_prob"], name=label, ax=axes[0]
        )
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title(f"{member_slug.title()} – Out-of-Fold ROC Curves")
    axes[0].grid(alpha=0.3)

    best_oof = best_res["oof_predictions"]
    cm = confusion_matrix(best_oof["y_true"], best_oof["y_pred"], labels=[0, 1])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Benign (0)", "Malignant (1)"]
    )
    disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title(
        f"Best Model Confusion Matrix ({best_res['metadata']['version']})"
    )

    fig.tight_layout()
    out_path = fig_dir / f"{member_slug}_roc_confusion.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_pairwise_member_tests(
    results_list: Sequence[Dict[str, Any]],
    member_slug: str,
    tables_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Run Wilcoxon & McNemar comparisons of V1 and V2 against V0 baseline."""
    if len(results_list) < 2:
        return pd.DataFrame()

    root = get_project_root()
    out_dir = tables_dir or ensure_project_dirs(root)["tables"]
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = results_list[0]
    rows: List[Dict[str, Any]] = []
    for challenger in results_list[1:]:
        comp = compare_two_experiments(
            baseline["fold_metrics"],
            challenger["fold_metrics"],
            baseline["oof_predictions"],
            challenger["oof_predictions"],
        )
        mcn = comp["mcnemar"]
        for _, wrow in comp["wilcoxon"].iterrows():
            rows.append(
                {
                    "baseline": baseline["experiment_id"],
                    "challenger": challenger["experiment_id"],
                    "metric": wrow["metric"],
                    "wilcoxon_p": wrow["p_value"],
                    "wilcoxon_sig": wrow["significant"],
                    "mcnemar_p": mcn["p_value"] if mcn else np.nan,
                    "mcnemar_sig": mcn["significant"] if mcn else False,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{member_slug}_statistical_tests.csv", index=False)
    return df
