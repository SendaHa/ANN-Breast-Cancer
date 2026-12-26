"""Sara Essid Tayari (ANN Team) – V0 Taguchi ANN, V1 S/N-Ratio Taguchi ANN, V2 Grid Search."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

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
from src.taguchi import run_taguchi_l9_search


def _plot_taguchi_effects(
    effects_df: pd.DataFrame, title: str, out_path: Path
) -> Path:
    """Plot Taguchi L9 factor main effects for S/N ratio across levels."""
    factors = list(effects_df["factor"].unique())
    fig, axes = plt.subplots(1, len(factors), figsize=(4 * len(factors), 4), sharey=False)
    if len(factors) == 1:
        axes = [axes]

    for ax, factor in zip(axes, factors):
        sub = effects_df[effects_df["factor"] == factor].sort_values("level_index")
        ax.plot(sub["level_value"], sub["avg_sn_ratio_db"], marker="o", linewidth=2, color="#2b6cb0")
        ax.set_title(factor.replace("_", " ").title())
        ax.set_xlabel("Level")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Mean S/N Ratio (dB)")
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiments(
    quick: bool = False,
    save_results: bool = True,
    folds_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Sara Essid Tayari's Taguchi L9, S/N-Ratio Taguchi, and Grid Search ANN experiments."""
    cfg = load_experiment_config("sara_taguchi.yaml")
    seed = int(cfg["random_seed"])
    set_global_seed(seed)

    root = get_project_root()
    dirs = ensure_project_dirs(root)
    base_out = Path(output_dir) if output_dir else dirs["results"]
    log_csv = base_out / "improvement_log.csv"

    X, y = load_wdbc()
    inner_splits = 2 if quick else int(cfg["inner_cv_splits"])
    factor_levels = dict(cfg["taguchi_factor_levels"])
    epochs = 40 if quick else 120

    def _build_from_taguchi(params: Dict[str, Any], s: int) -> Any:
        return make_model_pipeline(
            TorchANNClassifier(
                hidden_layer_sizes=(int(params["hidden_units"]),),
                activation=str(params["activation"]),
                learning_rate=float(params["learning_rate"]),
                weight_decay=float(params["weight_decay"]),
                max_epochs=epochs,
                batch_size=32,
                random_state=s,
            ),
            scale=True,
            random_state=s,
        )

    # V0: Classic Taguchi L9 (Mean Accuracy objective inside inner CV)
    v0_taguchi_logs: List[pd.DataFrame] = []

    def taguchi_mean_factory(
        X_train: pd.DataFrame, y_train: pd.Series, fold_id: int
    ) -> Tuple[Any, Dict[str, Any]]:
        fold_seed = seed + fold_id * 100
        t_res = run_taguchi_l9_search(
            X_train,
            y_train,
            factor_levels=factor_levels,
            objective="mean_accuracy",
            metric="accuracy",
            inner_cv_splits=inner_splits,
            random_state=fold_seed,
            pipeline_factory=_build_from_taguchi,
        )
        t_df = t_res["trials_table"].copy()
        t_df["outer_fold"] = fold_id
        v0_taguchi_logs.append(t_df)

        opt_params = t_res["optimal_params"]
        pipe = _build_from_taguchi(opt_params, fold_seed)
        pipe.fit(X_train, y_train)
        return pipe, {"taguchi_optimal_params": opt_params}

    res_v0 = evaluate_model(
        experiment_id="sara_v0_taguchi_ann",
        member="Sara Essid Tayari",
        version="V0",
        model_name="Taguchi L9 ANN (Mean Accuracy)",
        X=X,
        y=y,
        estimator_fn=taguchi_mean_factory,
        config_metadata={"objective": "mean_accuracy", "factor_levels": factor_levels, "epochs": epochs},
        folds_path=folds_path,
        output_dir=base_out,
        improvement_log_path=log_csv,
        save_results=save_results,
        random_seed=seed,
    )

    # V1: S/N-Ratio Taguchi ANN (Original Contribution – stability-oriented Larger-is-Better)
    effects = []
    ranks = []
    grid_logs = []
    v1_taguchi_logs: List[pd.DataFrame] = []

    def taguchi_sn_factory(
        X_train: pd.DataFrame, y_train: pd.Series, fold_id: int
    ) -> Tuple[Any, Dict[str, Any]]:
        fold_seed = seed + fold_id * 100
        t_res = run_taguchi_l9_search(
            X_train,
            y_train,
            factor_levels=factor_levels,
            objective="sn_larger_is_better",
            metric="accuracy",
            inner_cv_splits=inner_splits,
            random_state=fold_seed,
            pipeline_factory=_build_from_taguchi,
        )
        t_df = t_res["trials_table"].copy()
        t_df["outer_fold"] = fold_id
        v1_taguchi_logs.append(t_df)
        effects.append(t_res["main_effects_table"].assign(outer_fold=fold_id))
        ranks.append(t_res["factor_ranks"].assign(outer_fold=fold_id))

        opt_params = t_res["optimal_params"]
        pipe = _build_from_taguchi(opt_params, fold_seed)
        pipe.fit(X_train, y_train)
        return pipe, {
            "sn_optimal_params": opt_params,
            "top_factor": str(t_res["factor_ranks"].iloc[0]["factor"]),
        }

    res_v1 = evaluate_model(
        experiment_id="sara_v1_sn_taguchi_ann",
        member="Sara Essid Tayari",
        version="V1",
        model_name="S/N-Ratio Taguchi ANN (Original)",
        X=X,
        y=y,
        estimator_fn=taguchi_sn_factory,
        config_metadata={"objective": "sn_larger_is_better", "factor_levels": factor_levels, "epochs": epochs},
        folds_path=folds_path,
        output_dir=base_out,
        improvement_log_path=log_csv,
        save_results=save_results,
        random_seed=seed,
    )

    # V2: ANN + Grid Search strictly inside inner CV
    raw_grid = cfg["v2_grid_search"]["param_grid"]
    param_grid = {
        "model__hidden_layer_sizes": [tuple(x) for x in raw_grid["model__hidden_layer_sizes"]],
        "model__learning_rate": [float(x) for x in raw_grid["model__learning_rate"]],
        "model__activation": list(raw_grid["model__activation"]),
    }
    if quick:
        param_grid = {
            "model__hidden_layer_sizes": [(15,), (32,)],
            "model__learning_rate": [0.001, 0.005],
            "model__activation": ["relu"],
        }

    def grid_search_factory(
        X_train: pd.DataFrame, y_train: pd.Series, fold_id: int
    ) -> Tuple[Any, Dict[str, Any]]:
        fold_seed = seed + fold_id * 100
        base_pipe = make_model_pipeline(
            TorchANNClassifier(max_epochs=epochs, batch_size=32, random_state=fold_seed),
            scale=True,
            random_state=fold_seed,
        )
        inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=fold_seed)
        gs = GridSearchCV(
            estimator=base_pipe,
            param_grid=param_grid,
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        grid_logs.append(pd.DataFrame(gs.cv_results_)[
            ["params", "mean_test_score", "std_test_score", "rank_test_score"]
        ].assign(outer_fold=fold_id))
        return gs.best_estimator_, {
            "grid_best_params": gs.best_params_,
            "grid_best_score": float(gs.best_score_),
        }

    res_v2 = evaluate_model(
        experiment_id="sara_v2_ann_grid_search",
        member="Sara Essid Tayari",
        version="V2",
        model_name="ANN + Grid Search (Inner CV)",
        X=X,
        y=y,
        estimator_fn=grid_search_factory,
        config_metadata={"param_grid": str(param_grid), "inner_cv_splits": inner_splits, "epochs": epochs},
        folds_path=folds_path,
        output_dir=base_out,
        improvement_log_path=log_csv,
        save_results=save_results,
        random_seed=seed,
    )

    results_list: List[Dict[str, Any]] = [res_v0, res_v1, res_v2]
    comparison_df = save_member_summary_table(
        results_list, "sara", output_dir=base_out / "tables"
    )
    stats_df = run_pairwise_member_tests(
        results_list, "sara", tables_dir=base_out / "tables"
    )
    fig_paths = {}
    if save_results:
        tables_dir = base_out / "tables"
        fig_dir = base_out / "figures"
        if v0_taguchi_logs:
            pd.concat(v0_taguchi_logs, ignore_index=True).to_csv(
                tables_dir / "sara_taguchi_l9_mean_trials.csv", index=False
            )
        if v1_taguchi_logs:
            pd.concat(v1_taguchi_logs, ignore_index=True).to_csv(
                tables_dir / "sara_taguchi_l9_sn_trials.csv", index=False
            )
        pd.concat(grid_logs).to_csv(tables_dir / "sara_grid_trials.csv", index=False)
        pd.concat(ranks).to_csv(tables_dir / "sara_factor_ranks.csv", index=False)
        if effects:
            all_effects = pd.concat(effects, ignore_index=True)
            all_effects.to_csv(tables_dir / "sara_main_effects.csv", index=False)
            mean_effects = all_effects.groupby(
                ["factor", "level_index", "level_value"], sort=False, as_index=False
            )["avg_sn_ratio_db"].mean()
            fig_paths["taguchi_effects"] = str(
                _plot_taguchi_effects(
                    mean_effects,
                    "Sara Essid Tayari – Taguchi L9 S/N Ratio Main Effects (mean across outer folds)",
                    fig_dir / "sara_taguchi_main_effects.png",
                )
            )
        fig_paths["comparison"] = str(
            plot_member_comparison(
                results_list,
                "sara",
                "Sara Essid Tayari – Taguchi vs S/N Taguchi vs Grid Search",
                figures_dir=fig_dir,
            )
        )
        fig_paths["roc_cm"] = str(
            plot_roc_and_confusion(results_list, "sara", figures_dir=fig_dir)
        )

    return {
        "results": results_list,
        "comparison": comparison_df,
        "statistical_tests": stats_df,
        "figures": fig_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sara Essid Tayari's Taguchi & Grid Search experiments.")
    parser.add_argument("--quick", action="store_true", help="Run reduced inner CV / epochs for fast verification.")
    args = parser.parse_args()

    out = run_experiments(quick=args.quick)
    print("\n=== Sara Essid Tayari – Experiment Comparison ===")
    print(out["comparison"][["version", "model_name", "accuracy", "recall", "f1", "roc_auc", "mcc"]].to_string(index=False))


if __name__ == "__main__":
    main()
