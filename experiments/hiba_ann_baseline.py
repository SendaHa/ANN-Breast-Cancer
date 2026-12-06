"""Hiba Chebbi (ANN Team) – V0 Paper ANN Reproduction, V1 1-Layer+Optuna, V2 1-Layer+Dropout/WD."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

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
from src.optuna_search import build_pipeline_from_params, run_optuna_inner_cv
from src.preprocessing import make_model_pipeline


def run_experiments(
    quick: bool = False,
    save_results: bool = True,
    folds_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Hiba Chebbi's V0, V1, and V2 1-layer ANN experiments on shared outer CV folds."""
    cfg = load_experiment_config("hiba_ann_baseline.yaml")
    seed = int(cfg["random_seed"])
    set_global_seed(seed)

    root = get_project_root()
    dirs = ensure_project_dirs(root)
    base_out = Path(output_dir) if output_dir else dirs["results"]
    log_csv = base_out / "improvement_log.csv"

    X, y = load_wdbc()
    v0_cfg = cfg["v0_paper_ann"]
    v1_cfg = cfg["v1_optuna"]
    v2_cfg = cfg["v2_regularized"]

    # V0: Paper ANN Reproduction (Rahman et al., 2021: 1 hidden layer, 15 sigmoid units)
    v0_epochs = 40 if quick else int(v0_cfg["max_epochs"])
    v0_pipe = make_model_pipeline(
        TorchANNClassifier(
            hidden_layer_sizes=(int(v0_cfg["hidden_units"]),),
            activation=str(v0_cfg["activation"]),
            learning_rate=float(v0_cfg["learning_rate"]),
            max_epochs=v0_epochs,
            batch_size=int(v0_cfg["batch_size"]),
            random_state=seed,
        ),
        scale=True,
        random_state=seed,
    )
    res_v0 = evaluate_model(
        experiment_id="hiba_v0_paper_ann",
        member="Hiba Chebbi",
        version="V0",
        model_name="Paper ANN Reproduction (15 Sigmoid)",
        X=X,
        y=y,
        model_pipeline=v0_pipe,
        config_metadata={
            **v0_cfg,
            "max_epochs": v0_epochs,
            "reproduction_note": (
                "Original paper used MATLAB training (e.g., Levenberg-Marquardt / train-val-test splits); "
                "our implementation uses PyTorch Adam + StandardScaler strictly inside 5-fold Stratified CV."
            ),
        },
        folds_path=folds_path,
        output_dir=base_out,
        improvement_log_path=log_csv,
        save_results=save_results,
        random_seed=seed,
    )

    # V1: 1-Layer ANN + Optuna strictly inside inner CV
    n_trials = 4 if quick else int(v1_cfg["n_trials"])
    inner_splits = int(v1_cfg["inner_cv_splits"])

    def optuna_fold_factory(
        X_train: pd.DataFrame, y_train: pd.Series, fold_id: int
    ) -> Tuple[Any, Dict[str, Any]]:
        fold_seed = seed + fold_id * 100
        opt_res = run_optuna_inner_cv(
            X_train,
            y_train,
            n_trials=n_trials,
            inner_cv_splits=inner_splits,
            scoring=str(v1_cfg["scoring"]),
            random_state=fold_seed,
        )
        best_params = dict(opt_res["best_params"])
        if quick:
            best_params["max_epochs"] = min(int(best_params["max_epochs"]), 50)
        best_pipe = build_pipeline_from_params(best_params, random_state=fold_seed)
        best_pipe.fit(X_train, y_train)
        return best_pipe, {
            "optuna_best_params": best_params,
            "optuna_inner_score": opt_res["best_value"],
        }

    res_v1 = evaluate_model(
        experiment_id="hiba_v1_ann_optuna",
        member="Hiba Chebbi",
        version="V1",
        model_name="1-Layer ANN + Optuna (Inner CV)",
        X=X,
        y=y,
        estimator_fn=optuna_fold_factory,
        config_metadata={"n_trials": n_trials, "inner_cv_splits": inner_splits, "scoring": v1_cfg["scoring"]},
        folds_path=folds_path,
        output_dir=base_out,
        improvement_log_path=log_csv,
        save_results=save_results,
        random_seed=seed,
    )

    # V2: 1-Layer ANN + Dropout + Weight Decay + Early Stopping
    v2_epochs = 50 if quick else int(v2_cfg["max_epochs"])
    v2_pipe = make_model_pipeline(
        TorchANNClassifier(
            hidden_layer_sizes=(int(v2_cfg["hidden_units"]),),
            activation=str(v2_cfg["activation"]),
            dropout_rate=float(v2_cfg["dropout_rate"]),
            weight_decay=float(v2_cfg["weight_decay"]),
            learning_rate=float(v2_cfg["learning_rate"]),
            max_epochs=v2_epochs,
            batch_size=int(v2_cfg["batch_size"]),
            early_stopping=bool(v2_cfg["early_stopping"]),
            random_state=seed,
        ),
        scale=True,
        random_state=seed,
    )
    res_v2 = evaluate_model(
        experiment_id="hiba_v2_ann_regularized",
        member="Hiba Chebbi",
        version="V2",
        model_name="1-Layer ANN + Dropout & Weight Decay",
        X=X,
        y=y,
        model_pipeline=v2_pipe,
        config_metadata={**v2_cfg, "max_epochs": v2_epochs},
        folds_path=folds_path,
        output_dir=base_out,
        improvement_log_path=log_csv,
        save_results=save_results,
        random_seed=seed,
    )

    results_list: List[Dict[str, Any]] = [res_v0, res_v1, res_v2]
    comparison_df = save_member_summary_table(
        results_list, "hiba", output_dir=base_out / "tables"
    )
    stats_df = run_pairwise_member_tests(
        results_list, "hiba", tables_dir=base_out / "tables"
    )
    fig_paths = {}
    if save_results:
        fig_dir = base_out / "figures"
        fig_paths["comparison"] = str(
            plot_member_comparison(
                results_list,
                "hiba",
                "Hiba Chebbi – 1-Layer ANN Progression (V0 / V1 / V2)",
                figures_dir=fig_dir,
            )
        )
        fig_paths["roc_cm"] = str(
            plot_roc_and_confusion(results_list, "hiba", figures_dir=fig_dir)
        )

    return {
        "results": results_list,
        "comparison": comparison_df,
        "statistical_tests": stats_df,
        "figures": fig_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hiba Chebbi's ANN baseline & tuning experiments.")
    parser.add_argument("--quick", action="store_true", help="Run reduced epochs/trials for fast verification.")
    args = parser.parse_args()

    out = run_experiments(quick=args.quick)
    print("\n=== Hiba Chebbi – Experiment Comparison ===")
    print(out["comparison"][["version", "model_name", "accuracy", "recall", "f1", "roc_auc", "mcc"]].to_string(index=False))


if __name__ == "__main__":
    main()
