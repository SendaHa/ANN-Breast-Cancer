"""Senda Hajri (ANN Team) - Deep ANNs tuned with nested Optuna.

V0: 2-layer ANN, V1: 3-layer ANN, V2: 3-layer ANN + Dropout + BatchNorm.
For each shared outer fold, Optuna tunes the model with an inner CV on the
outer-training data only. The outer test fold is never used for tuning.

This script runs the same experiment as notebooks/members/senda_deep_ann.ipynb.
The references, decision threshold, ablation, XAI, and robustness analyses are in the notebook.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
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
from src.optuna_search import run_optuna_inner_cv
from src.preprocessing import make_model_pipeline

SLUG = "senda_optuna"
QUICK_MAX_EPOCHS = 35


def suggest_params(trial: Any, layers: List[List[int]], tune_dropout: bool) -> Dict[str, Any]:
    """Sample one configuration. The order of the calls matters for reproducibility."""
    params: Dict[str, Any] = {}
    for i, (low, high, step) in enumerate(layers, start=1):
        params[f"hidden_{i}"] = trial.suggest_int(f"hidden_{i}", low, high, step=step)
    params["activation"] = trial.suggest_categorical("activation", ["relu", "tanh", "leaky_relu"])
    params["learning_rate"] = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)
    params["batch_size"] = trial.suggest_categorical("batch_size", [16, 32, 64])
    params["max_epochs"] = trial.suggest_int("max_epochs", 100, 200, step=25)
    params["weight_decay"] = trial.suggest_float("weight_decay", 1e-7, 1e-2, log=True)
    if tune_dropout:
        params["dropout_rate"] = trial.suggest_float("dropout_rate", 0.10, 0.50, step=0.05)
    return params


def to_model_params(params: Dict[str, Any], base: Dict[str, Any], quick: bool) -> Dict[str, Any]:
    """Convert Optuna parameters into TorchANNClassifier arguments."""
    n_layers = len(base["hidden_layer_sizes"])
    epochs = int(params["max_epochs"])
    return {
        "activation": str(params["activation"]),
        "learning_rate": float(params["learning_rate"]),
        "batch_size": int(params["batch_size"]),
        "max_epochs": min(epochs, QUICK_MAX_EPOCHS) if quick else epochs,
        "weight_decay": float(params["weight_decay"]),
        "hidden_layer_sizes": tuple(int(params[f"hidden_{i}"]) for i in range(1, n_layers + 1)),
        "dropout_rate": float(params.get("dropout_rate", 0.0)),
        "use_batch_norm": bool(base["use_batch_norm"]),
        "early_stopping": bool(base["early_stopping"]),
    }


def make_nested_estimator(
    version: str,
    spec: Dict[str, Any],
    tuning: Dict[str, Any],
    seed: int,
    device: str,
    quick: bool,
    trials_dir: Optional[Path],
) -> Callable[[pd.DataFrame, pd.Series, int], Tuple[Any, Dict[str, Any]]]:
    """Return the function that tunes and refits one version on an outer-training fold."""

    def build(params: Dict[str, Any], model_seed: int) -> Any:
        ann = TorchANNClassifier(**params, random_state=model_seed, device=device)
        return make_model_pipeline(ann, scale=True, random_state=model_seed)

    def estimator_fn(X_train: pd.DataFrame, y_train: pd.Series, fold_id: int) -> Tuple[Any, Dict[str, Any]]:
        fold_seed = seed + fold_id
        n_trials = int(tuning["quick_n_trials"] if quick else tuning["n_trials"])
        search = run_optuna_inner_cv(
            X_train,
            y_train,
            n_trials=n_trials,
            inner_cv_splits=int(tuning["inner_cv_splits"]),
            scoring=str(tuning["scoring"]),
            random_state=fold_seed,
            trial_pipeline_fn=lambda trial, trial_seed: build(
                to_model_params(
                    suggest_params(trial, spec["layers"], spec["tune_dropout"]), spec["base"], quick
                ),
                trial_seed,
            ),
        )
        if trials_dir is not None:
            trials_dir.mkdir(parents=True, exist_ok=True)
            search["trials_df"].to_csv(
                trials_dir / f"senda_{version.lower()}_optuna_trials_fold_{fold_id}.csv", index=False
            )

        # Refit on the complete outer-training fold, never on the outer test fold.
        best = to_model_params(search["best_params"], spec["base"], quick)
        pipeline = build(best, fold_seed)
        pipeline.fit(X_train, y_train)
        print(f"  {version} fold {fold_id}: inner {search['scoring']} = {search['best_value']:.4f}")
        return pipeline, {
            "tuning_method": "Optuna TPE with inner StratifiedKFold",
            "inner_cv_splits": int(tuning["inner_cv_splits"]),
            "n_trials": n_trials,
            "scoring": search["scoring"],
            "best_inner_cv_score": search["best_value"],
            "best_params": {**best, "hidden_layer_sizes": list(best["hidden_layer_sizes"])},
        }

    return estimator_fn


def run_experiments(
    quick: bool = False,
    save_results: bool = True,
    folds_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run V0, V1, and V2 with nested Optuna tuning on the shared outer folds.

    A quick run, or a run with save_results=False, writes to a temporary folder unless
    output_dir is given, so it can never replace the final results.
    """
    cfg = load_experiment_config("senda_deep_ann.yaml")
    seed = int(cfg["random_seed"])
    tuning = cfg["optuna"]
    set_global_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device}")

    if output_dir is not None:
        base_out = Path(output_dir)
    elif quick or not save_results:
        base_out = Path(tempfile.mkdtemp(prefix="senda_quick_"))
    else:
        base_out = ensure_project_dirs(get_project_root())["results"]
    base_out.mkdir(parents=True, exist_ok=True)
    tables_dir = base_out / "tables"
    print(f"Output folder: {base_out}")

    X, y = load_wdbc()
    n_trials = int(tuning["quick_n_trials"] if quick else tuning["n_trials"])
    results_list: List[Dict[str, Any]] = []

    for version, spec in cfg["optuna_versions"].items():
        print(f"\nStarting {version}: {spec['model_name']} ({n_trials} trials per outer fold)")
        results_list.append(
            evaluate_model(
                experiment_id=spec["experiment_id"],
                member="Senda Hajri",
                version=version,
                model_name=spec["model_name"],
                X=X,
                y=y,
                estimator_fn=make_nested_estimator(
                    version, spec, tuning, seed, device, quick, tables_dir if save_results else None
                ),
                config_metadata={
                    "base_config": spec["base"],
                    "tuning": {
                        "method": "Optuna TPE",
                        "n_trials_per_outer_fold": n_trials,
                        "inner_cv_splits": int(tuning["inner_cv_splits"]),
                        "scoring": str(tuning["scoring"]),
                        "nested_cv": True,
                    },
                },
                folds_path=folds_path,
                output_dir=base_out,
                improvement_log_path=base_out / "improvement_log.csv",
                save_results=save_results,
                random_seed=seed,
            )
        )

    comparison_df = save_member_summary_table(results_list, SLUG, output_dir=tables_dir)
    stats_df = run_pairwise_member_tests(results_list, SLUG, tables_dir=tables_dir)

    fig_paths: Dict[str, str] = {}
    if save_results:
        fig_dir = base_out / "figures"
        fig_paths["comparison"] = str(
            plot_member_comparison(
                results_list,
                SLUG,
                "Senda – Nested Optuna Tuning: V0 vs V1 vs V2",
                figures_dir=fig_dir,
            )
        )
        fig_paths["roc_cm"] = str(plot_roc_and_confusion(results_list, SLUG, figures_dir=fig_dir))

    return {
        "results": results_list,
        "comparison": comparison_df,
        "statistical_tests": stats_df,
        "figures": fig_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Senda Hajri's Deep ANN experiments with nested Optuna.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast check: 2 trials per fold and fewer epochs, written to a temporary folder.",
    )
    args = parser.parse_args()

    output = run_experiments(quick=args.quick)
    print("\n=== Senda Hajri – Experiment Comparison ===")
    columns = ["version", "model_name", "accuracy", "recall", "f1", "roc_auc", "mcc"]
    print(output["comparison"][columns].to_string(index=False))


if __name__ == "__main__":
    main()
