
"""Senda Hajri (ANN Team) – V0 2-Layer ANN, V1 3-Layer ANN,
V2 Deep ANN + Dropout + BatchNorm.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from experiments.common import (
    load_experiment_config,
    plot_member_comparison,
    plot_roc_and_confusion,
    run_pairwise_member_tests,
    save_member_summary_table,
)
from src.config import ensure_project_dirs, get_project_root, set_global_seed
from src.data import load_wdbc
from src.evaluate import evaluate_model
from src.models import TorchANNClassifier
from src.preprocessing import make_model_pipeline


def run_experiments(
    quick: bool = False,
    save_results: bool = True,
    folds_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Senda's V0, V1, and V2 ANN experiments using shared outer folds."""

    # Load configuration and initialize random seed
    cfg = load_experiment_config("senda_deep_ann.yaml")
    seed = int(cfg["random_seed"])
    set_global_seed(seed)

    # Automatically select GPU if available, otherwise use CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Initialize project directories
    root = get_project_root()
    dirs = ensure_project_dirs(root)

    base_out = Path(output_dir) if output_dir else dirs["results"]
    base_out.mkdir(parents=True, exist_ok=True)

    log_csv = base_out / "improvement_log.csv"

    # Load dataset
    X, y = load_wdbc()

    # Load model configurations
    v0_cfg = cfg["v0_two_layer"]
    v1_cfg = cfg["v1_three_layer"]
    v2_cfg = cfg["v2_deep_bn_dropout"]

    # Define the three ANN experiments
    specs = [
        (
            "senda_v0_ann_2layer",
            "V0",
            "2-Layer ANN",
            TorchANNClassifier(
                hidden_layer_sizes=tuple(v0_cfg["hidden_layer_sizes"]),
                activation=str(v0_cfg["activation"]),
                learning_rate=float(v0_cfg["learning_rate"]),
                max_epochs=45 if quick else int(v0_cfg["max_epochs"]),
                batch_size=int(v0_cfg["batch_size"]),
                random_state=seed,
                device=device,
            ),
            v0_cfg,
        ),
        (
            "senda_v1_ann_3layer",
            "V1",
            "3-Layer ANN",
            TorchANNClassifier(
                hidden_layer_sizes=tuple(v1_cfg["hidden_layer_sizes"]),
                activation=str(v1_cfg["activation"]),
                learning_rate=float(v1_cfg["learning_rate"]),
                max_epochs=45 if quick else int(v1_cfg["max_epochs"]),
                batch_size=int(v1_cfg["batch_size"]),
                random_state=seed,
                device=device,
            ),
            v1_cfg,
        ),
        (
            "senda_v2_deep_ann_dropout_bn",
            "V2",
            "Deep ANN + Dropout + BatchNorm",
            TorchANNClassifier(
                hidden_layer_sizes=tuple(v2_cfg["hidden_layer_sizes"]),
                activation=str(v2_cfg["activation"]),
                dropout_rate=float(v2_cfg["dropout_rate"]),
                use_batch_norm=bool(v2_cfg["use_batch_norm"]),
                weight_decay=float(v2_cfg["weight_decay"]),
                learning_rate=float(v2_cfg["learning_rate"]),
                max_epochs=55 if quick else int(v2_cfg["max_epochs"]),
                batch_size=int(v2_cfg["batch_size"]),
                early_stopping=bool(v2_cfg["early_stopping"]),
                random_state=seed,
                device=device,
            ),
            v2_cfg,
        ),
    ]

    # Train and evaluate all models
    results_list: List[Dict[str, Any]] = []

    for exp_id, version, model_name, clf, meta_cfg in specs:
        print(f"\nStarting {version}: {model_name}")

        pipeline = make_model_pipeline(
            clf,
            scale=True,
            random_state=seed,
        )

        result = evaluate_model(
            experiment_id=exp_id,
            member="Senda Hajri",
            version=version,
            model_name=model_name,
            X=X,
            y=y,
            model_pipeline=pipeline,
            config_metadata=meta_cfg,
            folds_path=folds_path,
            output_dir=base_out,
            improvement_log_path=log_csv,
            save_results=save_results,
            random_seed=seed,
        )

        results_list.append(result)

    # Generate comparison table
    comparison_df = save_member_summary_table(
        results_list,
        "senda",
        output_dir=base_out / "tables",
    )

    # Run pairwise statistical tests
    stats_df = run_pairwise_member_tests(
        results_list,
        "senda",
        tables_dir=base_out / "tables",
    )

    # Generate figures when requested
    fig_paths = {}

    if save_results:
        fig_dir = base_out / "figures"

        fig_paths["comparison"] = str(
            plot_member_comparison(
                results_list,
                "senda",
                "Senda Hajri – Deep ANN Depth & Normalization Study",
                figures_dir=fig_dir,
            )
        )

        fig_paths["roc_cm"] = str(
            plot_roc_and_confusion(
                results_list,
                "senda",
                figures_dir=fig_dir,
            )
        )

    # Return all experiment outputs
    return {
        "results": results_list,
        "comparison": comparison_df,
        "statistical_tests": stats_df,
        "figures": fig_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Senda Hajri's Deep ANN experiments."
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced epochs for fast verification.",
    )

    args = parser.parse_args()

    output = run_experiments(quick=args.quick)

    print("\n=== Senda Hajri – Experiment Comparison ===")

    columns = [
        "version",
        "model_name",
        "accuracy",
        "recall",
        "f1",
        "roc_auc",
        "mcc",
    ]

    print(output["comparison"][columns].to_string(index=False))


if __name__ == "__main__":
    main()
