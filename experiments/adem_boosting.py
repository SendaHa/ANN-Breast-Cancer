"""Adem Ben Amara (Ensemble Team) – V0 AdaBoost, V1 Gradient Boosting, V2 XGBoost."""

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
from src.models import (
    build_adaboost_classifier,
    build_gradient_boosting_classifier,
    build_xgboost_classifier,
)
from src.preprocessing import make_model_pipeline


def run_experiments(
    quick: bool = False,
    save_results: bool = True,
    folds_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Adem Ben Amara's AdaBoost, Gradient Boosting, and XGBoost experiments."""
    cfg = load_experiment_config("adem_boosting.yaml")
    seed = int(cfg["random_seed"])
    set_global_seed(seed)

    root = get_project_root()
    dirs = ensure_project_dirs(root)
    base_out = Path(output_dir) if output_dir else dirs["results"]
    log_csv = base_out / "improvement_log.csv"

    X, y = load_wdbc()
    v0_cfg = cfg["v0_adaboost"]
    v1_cfg = cfg["v1_gradient_boosting"]
    v2_cfg = cfg["v2_xgboost"]

    n_ada = 40 if quick else int(v0_cfg["n_estimators"])
    n_gb = 40 if quick else int(v1_cfg["n_estimators"])
    n_xgb = 50 if quick else int(v2_cfg["n_estimators"])

    specs = [
        (
            "adem_v0_adaboost",
            "V0",
            "AdaBoost",
            build_adaboost_classifier(
                n_estimators=n_ada,
                learning_rate=float(v0_cfg["learning_rate"]),
                max_depth=int(v0_cfg["max_depth"]),
                random_state=seed,
            ),
            {**v0_cfg, "n_estimators": n_ada},
        ),
        (
            "adem_v1_gradient_boosting",
            "V1",
            "Gradient Boosting",
            build_gradient_boosting_classifier(
                n_estimators=n_gb,
                learning_rate=float(v1_cfg["learning_rate"]),
                max_depth=int(v1_cfg["max_depth"]),
                subsample=float(v1_cfg["subsample"]),
                random_state=seed,
            ),
            {**v1_cfg, "n_estimators": n_gb},
        ),
        (
            "adem_v2_xgboost",
            "V2",
            "XGBoost",
            build_xgboost_classifier(
                n_estimators=n_xgb,
                learning_rate=float(v2_cfg["learning_rate"]),
                max_depth=int(v2_cfg["max_depth"]),
                subsample=float(v2_cfg["subsample"]),
                colsample_bytree=float(v2_cfg["colsample_bytree"]),
                reg_lambda=float(v2_cfg["reg_lambda"]),
                random_state=seed,
            ),
            {**v2_cfg, "n_estimators": n_xgb},
        ),
    ]

    results_list: List[Dict[str, Any]] = []
    for exp_id, ver, name, clf, meta_cfg in specs:
        pipe = make_model_pipeline(clf, scale=False, random_state=seed)
        res = evaluate_model(
            experiment_id=exp_id,
            member="Adem Ben Amara",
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
        results_list, "adem", output_dir=base_out / "tables"
    )
    stats_df = run_pairwise_member_tests(
        results_list, "adem", tables_dir=base_out / "tables"
    )
    fig_paths = {}
    if save_results:
        fig_dir = base_out / "figures"
        fig_paths["comparison"] = str(
            plot_member_comparison(
                results_list,
                "adem",
                "Adem Ben Amara – AdaBoost, Gradient Boosting & XGBoost",
                figures_dir=fig_dir,
            )
        )
        fig_paths["roc_cm"] = str(
            plot_roc_and_confusion(results_list, "adem", figures_dir=fig_dir)
        )

    return {
        "results": results_list,
        "comparison": comparison_df,
        "statistical_tests": stats_df,
        "figures": fig_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Adem Ben Amara's boosting experiments.")
    parser.add_argument("--quick", action="store_true", help="Run fewer boosting stages for fast verification.")
    args = parser.parse_args()

    out = run_experiments(quick=args.quick)
    print("\n=== Adem Ben Amara – Experiment Comparison ===")
    print(out["comparison"][["version", "model_name", "accuracy", "recall", "f1", "roc_auc", "mcc"]].to_string(index=False))


if __name__ == "__main__":
    main()
