"""Taher Menchawi (Ensemble Team) – V0 Voting, V1 Stacking (LR), V2 Stacking (ANN)."""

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
    TorchANNClassifier,
    build_random_forest_classifier,
    build_stacking_ann_ensemble,
    build_stacking_lr_ensemble,
    build_voting_ensemble,
    build_xgboost_classifier,
)
from src.preprocessing import make_model_pipeline


def _build_base_learners(quick: bool, seed: int) -> List[Any]:
    """Construct diverse ANN + Random Forest + XGBoost base learners for hybrid ensembles."""
    ann = TorchANNClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        dropout_rate=0.2,
        weight_decay=1e-4,
        max_epochs=40 if quick else 120,
        random_state=seed,
    )
    rf = build_random_forest_classifier(n_estimators=50 if quick else 150, random_state=seed)
    xgb = build_xgboost_classifier(n_estimators=50 if quick else 150, random_state=seed)
    return [("ann", ann), ("rf", rf), ("xgb", xgb)]


def run_experiments(
    quick: bool = False,
    save_results: bool = True,
    folds_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Taher Menchawi's Voting, Stacking-LR, and Stacking-ANN experiments."""
    cfg = load_experiment_config("taher_stacking.yaml")
    seed = int(cfg["random_seed"])
    set_global_seed(seed)

    root = get_project_root()
    dirs = ensure_project_dirs(root)
    base_out = Path(output_dir) if output_dir else dirs["results"]
    log_csv = base_out / "improvement_log.csv"

    X, y = load_wdbc()
    v0_cfg = cfg["v0_voting"]
    v1_cfg = cfg["v1_stacking_lr"]
    v2_cfg = cfg["v2_stacking_ann"]
    cv_inner = 2 if quick else int(cfg["stacking_cv"])

    specs = [
        (
            "taher_v0_voting",
            "V0",
            "Soft Voting (ANN + RF + XGBoost)",
            build_voting_ensemble(
                estimators=_build_base_learners(quick, seed),
                weights=list(v0_cfg["weights"]),
                random_state=seed,
            ),
            v0_cfg,
        ),
        (
            "taher_v1_stacking_lr",
            "V1",
            "Stacking (Logistic Regression Meta)",
            build_stacking_lr_ensemble(
                estimators=_build_base_learners(quick, seed),
                cv=cv_inner,
                random_state=seed,
            ),
            {**v1_cfg, "cv": cv_inner},
        ),
        (
            "taher_v2_stacking_ann",
            "V2",
            "Stacking (ANN Meta-Learner)",
            build_stacking_ann_ensemble(
                estimators=_build_base_learners(quick, seed),
                cv=cv_inner,
                meta_hidden_units=tuple(v2_cfg["meta_hidden_units"]),
                random_state=seed,
            ),
            {**v2_cfg, "cv": cv_inner},
        ),
    ]

    results_list: List[Dict[str, Any]] = []
    for exp_id, ver, name, clf, meta_cfg in specs:
        # Scale inside outer training fold so the ANN base learner receives standardized inputs.
        pipe = make_model_pipeline(clf, scale=True, random_state=seed)
        res = evaluate_model(
            experiment_id=exp_id,
            member="Taher Menchawi",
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
        results_list, "taher", output_dir=base_out / "tables"
    )
    stats_df = run_pairwise_member_tests(
        results_list, "taher", tables_dir=base_out / "tables"
    )
    fig_paths = {}
    if save_results:
        fig_dir = base_out / "figures"
        fig_paths["comparison"] = str(
            plot_member_comparison(
                results_list,
                "taher",
                "Taher Menchawi – Voting vs Stacking (LR) vs Stacking (ANN)",
                figures_dir=fig_dir,
            )
        )
        fig_paths["roc_cm"] = str(
            plot_roc_and_confusion(results_list, "taher", figures_dir=fig_dir)
        )

    return {
        "results": results_list,
        "comparison": comparison_df,
        "statistical_tests": stats_df,
        "figures": fig_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Taher Menchawi's Voting & Stacking experiments.")
    parser.add_argument("--quick", action="store_true", help="Run reduced inner CV & epochs for fast verification.")
    args = parser.parse_args()

    out = run_experiments(quick=args.quick)
    print("\n=== Taher Menchawi – Experiment Comparison ===")
    print(out["comparison"][["version", "model_name", "accuracy", "recall", "f1", "roc_auc", "mcc"]].to_string(index=False))


if __name__ == "__main__":
    main()
