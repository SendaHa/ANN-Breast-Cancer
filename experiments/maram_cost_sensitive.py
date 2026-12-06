"""Maram Abedlaadhim (ANN Team) – V0 Cost-Sensitive ANN, V1 Focal Loss, V2 Class Weights."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    """Run Maram Abedlaadhim's V0, V1, and V2 imbalance-aware ANN experiments."""
    cfg = load_experiment_config("maram_cost_sensitive.yaml")
    seed = int(cfg["random_seed"])
    set_global_seed(seed)

    root = get_project_root()
    dirs = ensure_project_dirs(root)
    base_out = Path(output_dir) if output_dir else dirs["results"]
    log_csv = base_out / "improvement_log.csv"

    X, y = load_wdbc()
    v0_cfg = cfg["v0_cost_sensitive"]
    v1_cfg = cfg["v1_focal_loss"]
    v2_cfg = cfg["v2_class_weights"]

    specs = [
        (
            "maram_v0_cost_sensitive_ann",
            "V0",
            "Cost-Sensitive ANN",
            TorchANNClassifier(
                hidden_layer_sizes=tuple(v0_cfg["hidden_layer_sizes"]),
                activation=str(v0_cfg["activation"]),
                loss_type="cost_sensitive",
                fn_cost=float(v0_cfg["fn_cost"]),
                fp_cost=float(v0_cfg["fp_cost"]),
                learning_rate=float(v0_cfg["learning_rate"]),
                max_epochs=45 if quick else int(v0_cfg["max_epochs"]),
                batch_size=int(v0_cfg["batch_size"]),
                random_state=seed,
            ),
            v0_cfg,
        ),
        (
            "maram_v1_focal_loss_ann",
            "V1",
            "ANN + Focal Loss",
            TorchANNClassifier(
                hidden_layer_sizes=tuple(v1_cfg["hidden_layer_sizes"]),
                activation=str(v1_cfg["activation"]),
                loss_type="focal",
                focal_alpha=float(v1_cfg["focal_alpha"]),
                focal_gamma=float(v1_cfg["focal_gamma"]),
                learning_rate=float(v1_cfg["learning_rate"]),
                max_epochs=45 if quick else int(v1_cfg["max_epochs"]),
                batch_size=int(v1_cfg["batch_size"]),
                random_state=seed,
            ),
            v1_cfg,
        ),
        (
            "maram_v2_class_weights_ann",
            "V2",
            "ANN + Class Weights",
            TorchANNClassifier(
                hidden_layer_sizes=tuple(v2_cfg["hidden_layer_sizes"]),
                activation=str(v2_cfg["activation"]),
                loss_type="class_weight",
                auto_pos_weight=bool(v2_cfg["auto_pos_weight"]),
                learning_rate=float(v2_cfg["learning_rate"]),
                max_epochs=45 if quick else int(v2_cfg["max_epochs"]),
                batch_size=int(v2_cfg["batch_size"]),
                random_state=seed,
            ),
            v2_cfg,
        ),
    ]

    results_list: List[Dict[str, Any]] = []
    for exp_id, ver, name, clf, meta_cfg in specs:
        pipe = make_model_pipeline(clf, scale=True, random_state=seed)
        res = evaluate_model(
            experiment_id=exp_id,
            member="Maram Abedlaadhim",
            version=ver,
            model_name=name,
            X=X,
            y=y,
            model_pipeline=pipe,
            config_metadata=meta_cfg,
            folds_path=folds_path,
            output_dir=base_out,
            improvement_log_path=log_csv,
            save_results=save_results,
            random_seed=seed,
        )
        results_list.append(res)

    comparison_df = save_member_summary_table(
        results_list, "maram", output_dir=base_out / "tables"
    )
    stats_df = run_pairwise_member_tests(
        results_list, "maram", tables_dir=base_out / "tables"
    )
    fig_paths = {}
    if save_results:
        fig_dir = base_out / "figures"
        fig_paths["comparison"] = str(
            plot_member_comparison(
                results_list,
                "maram",
                "Maram Abedlaadhim – Cost-Sensitive, Focal Loss & Class Weights",
                figures_dir=fig_dir,
            )
        )
        fig_paths["roc_cm"] = str(
            plot_roc_and_confusion(results_list, "maram", figures_dir=fig_dir)
        )

    return {
        "results": results_list,
        "comparison": comparison_df,
        "statistical_tests": stats_df,
        "figures": fig_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Maram Abedlaadhim's cost-sensitive ANN experiments.")
    parser.add_argument("--quick", action="store_true", help="Run reduced epochs for fast verification.")
    args = parser.parse_args()

    out = run_experiments(quick=args.quick)
    print("\n=== Maram Abedlaadhim – Experiment Comparison ===")
    print(out["comparison"][["version", "model_name", "accuracy", "recall", "specificity", "f1", "roc_auc", "mcc"]].to_string(index=False))


if __name__ == "__main__":
    main()
