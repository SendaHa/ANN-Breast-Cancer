"""Ala Bouhlila (Ensemble Team) – V0 Bagging, V1 Random Forest, V2 Extra Trees."""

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
    build_bagging_classifier,
    build_extra_trees_classifier,
    build_random_forest_classifier,
)
from src.preprocessing import make_model_pipeline


def run_experiments(
    quick: bool = False,
    save_results: bool = True,
    folds_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Ala Bouhlila's Bagging, Random Forest, and Extra Trees experiments."""
    cfg = load_experiment_config("ala_bagging.yaml")
    seed = int(cfg["random_seed"])
    set_global_seed(seed)

    root = get_project_root()
    dirs = ensure_project_dirs(root)
    base_out = Path(output_dir) if output_dir else dirs["results"]
    log_csv = base_out / "improvement_log.csv"

    X, y = load_wdbc()
    v0_cfg = cfg["v0_bagging"]
    v1_cfg = cfg["v1_random_forest"]
    v2_cfg = cfg["v2_extra_trees"]

    n_bag = 30 if quick else int(v0_cfg["n_estimators"])
    n_rf = 50 if quick else int(v1_cfg["n_estimators"])
    n_et = 50 if quick else int(v2_cfg["n_estimators"])

    specs = [
        (
            "ala_v0_bagging",
            "V0",
            "Bagging Classifier",
            build_bagging_classifier(
                n_estimators=n_bag,
                max_samples=float(v0_cfg["max_samples"]),
                max_features=float(v0_cfg["max_features"]),
                random_state=seed,
            ),
            {**v0_cfg, "n_estimators": n_bag},
        ),
        (
            "ala_v1_random_forest",
            "V1",
            "Random Forest",
            build_random_forest_classifier(
                n_estimators=n_rf,
                max_depth=v1_cfg["max_depth"],
                min_samples_leaf=int(v1_cfg["min_samples_leaf"]),
                class_weight=v1_cfg["class_weight"],
                random_state=seed,
            ),
            {**v1_cfg, "n_estimators": n_rf},
        ),
        (
            "ala_v2_extra_trees",
            "V2",
            "Extra Trees",
            build_extra_trees_classifier(
                n_estimators=n_et,
                max_depth=v2_cfg["max_depth"],
                min_samples_leaf=int(v2_cfg["min_samples_leaf"]),
                class_weight=v2_cfg["class_weight"],
                random_state=seed,
            ),
            {**v2_cfg, "n_estimators": n_et},
        ),
    ]

    results_list: List[Dict[str, Any]] = []
    for exp_id, ver, name, clf, meta_cfg in specs:
        pipe = make_model_pipeline(clf, scale=False, random_state=seed)
        res = evaluate_model(
            experiment_id=exp_id,
            member="Ala Bouhlila",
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
        results_list, "ala", output_dir=base_out / "tables"
    )
    stats_df = run_pairwise_member_tests(
        results_list, "ala", tables_dir=base_out / "tables"
    )
    fig_paths = {}
    if save_results:
        fig_dir = base_out / "figures"
        fig_paths["comparison"] = str(
            plot_member_comparison(
                results_list,
                "ala",
                "Ala Bouhlila – Bagging, Random Forest & Extra Trees",
                figures_dir=fig_dir,
            )
        )
        fig_paths["roc_cm"] = str(
            plot_roc_and_confusion(results_list, "ala", figures_dir=fig_dir)
        )

    return {
        "results": results_list,
        "comparison": comparison_df,
        "statistical_tests": stats_df,
        "figures": fig_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ala Bouhlila's bagging & randomized tree experiments.")
    parser.add_argument("--quick", action="store_true", help="Run fewer trees for fast verification.")
    args = parser.parse_args()

    out = run_experiments(quick=args.quick)
    print("\n=== Ala Bouhlila – Experiment Comparison ===")
    print(out["comparison"][["version", "model_name", "accuracy", "recall", "f1", "roc_auc", "mcc"]].to_string(index=False))


if __name__ == "__main__":
    main()
