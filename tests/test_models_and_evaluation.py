"""Integration tests for PyTorch ANN variants, Taguchi, Optuna, evaluation, robustness, and XAI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data import load_wdbc
from src.evaluate import evaluate_model
from src.models import (
    TorchANNClassifier,
    build_adaboost_classifier,
    build_bagging_classifier,
    build_extra_trees_classifier,
    build_gradient_boosting_classifier,
    build_random_forest_classifier,
    build_stacking_ann_ensemble,
    build_stacking_lr_ensemble,
    build_voting_ensemble,
    build_xgboost_classifier,
)
from src.optuna_search import run_optuna_inner_cv
from src.preprocessing import make_model_pipeline
from src.robustness import (
    evaluate_missingness_robustness,
    evaluate_noise_robustness,
    evaluate_training_size_sensitivity,
)
from src.splits import get_or_create_outer_folds
from src.taguchi import L9_ORTHOGONAL_ARRAY, run_taguchi_l9_search
from src.xai import (
    compute_lime_local_explanation,
    compute_permutation_importance,
    compute_shap_importance,
)


def test_torch_ann_clone_and_all_loss_modes() -> None:
    X, y = load_wdbc()
    X_sub, y_sub = X.iloc[:120], y.iloc[:120]

    for loss_type in ("bce", "class_weight", "cost_sensitive", "focal"):
        clf = TorchANNClassifier(
            hidden_layer_sizes=(16, 8),
            dropout_rate=0.1,
            use_batch_norm=True,
            loss_type=loss_type,
            auto_pos_weight=(loss_type == "class_weight"),
            max_epochs=10,
            batch_size=32,
            random_state=42,
        )
        cloned = clone(clf)
        pipe = make_model_pipeline(cloned, scale=True, random_state=42)
        pipe.fit(X_sub, y_sub)
        probs = pipe.predict_proba(X_sub[:10])
        preds = pipe.predict(X_sub[:10])

        assert probs.shape == (10, 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        assert set(preds).issubset({0, 1})


def test_evaluate_model_export_and_reproducibility(tmp_path: Path) -> None:
    X, y = load_wdbc()
    folds_file = tmp_path / "folds.json"
    out_dir = tmp_path / "results"
    log_csv = out_dir / "improvement_log.csv"
    get_or_create_outer_folds(X, y, folds_path=folds_file, n_splits=3, random_state=42)

    pipe = make_model_pipeline(
        TorchANNClassifier(hidden_layer_sizes=(15,), activation="sigmoid", max_epochs=20, random_state=42),
        scale=True,
        random_state=42,
    )

    res1 = evaluate_model(
        experiment_id="test_ann_repro",
        member="Tester",
        version="V0",
        model_name="Test ANN",
        X=X,
        y=y,
        model_pipeline=pipe,
        folds_path=folds_file,
        output_dir=out_dir,
        improvement_log_path=log_csv,
        save_results=True,
        random_seed=42,
    )
    res2 = evaluate_model(
        experiment_id="test_ann_repro",
        member="Tester",
        version="V0",
        model_name="Test ANN",
        X=X,
        y=y,
        model_pipeline=pipe,
        folds_path=folds_file,
        output_dir=out_dir,
        improvement_log_path=log_csv,
        save_results=True,
        random_seed=42,
    )

    assert np.allclose(res1["fold_metrics"]["accuracy"], res2["fold_metrics"]["accuracy"])
    assert Path(res1["paths"]["folds_csv"]).is_file()
    assert Path(res1["paths"]["summary_csv"]).is_file()
    assert Path(res1["paths"]["oof_csv"]).is_file()
    assert Path(res1["paths"]["metadata_json"]).is_file()
    assert log_csv.is_file()

    # Upsert guarantees only 1 row for the same experiment_id
    log_df = pd.read_csv(log_csv)
    assert len(log_df[log_df["experiment_id"] == "test_ann_repro"]) == 1


def test_taguchi_l9_and_optuna_inner_cv() -> None:
    assert len(L9_ORTHOGONAL_ARRAY) == 9
    X, y = load_wdbc()
    X_tr, y_tr = X.iloc[:200], y.iloc[:200]

    factor_levels = {
        "hidden_units": [8, 15, 24],
        "learning_rate": [0.001, 0.003, 0.005],
        "weight_decay": [0.0, 1e-4, 1e-3],
        "activation": ["relu", "sigmoid", "tanh"],
    }

    def fast_factory(params, seed):
        return make_model_pipeline(
            TorchANNClassifier(
                hidden_layer_sizes=(int(params["hidden_units"]),),
                activation=str(params["activation"]),
                learning_rate=float(params["learning_rate"]),
                weight_decay=float(params["weight_decay"]),
                max_epochs=10,
                random_state=seed,
            ),
            scale=True,
            random_state=seed,
        )

    t_res = run_taguchi_l9_search(
        X_tr,
        y_tr,
        factor_levels=factor_levels,
        objective="sn_larger_is_better",
        inner_cv_splits=2,
        random_state=42,
        pipeline_factory=fast_factory,
    )
    assert len(t_res["trials_table"]) == 9
    assert len(t_res["factor_ranks"]) == 4
    assert set(t_res["optimal_params"].keys()) == set(factor_levels.keys())

    opt_res = run_optuna_inner_cv(X_tr, y_tr, n_trials=2, inner_cv_splits=2, random_state=42)
    assert "hidden_units" in opt_res["best_params"]
    assert 0.0 <= opt_res["best_value"] <= 1.0


def test_robustness_and_xai_smoke(tmp_path: Path) -> None:
    X, y = load_wdbc()
    folds_file = tmp_path / "folds.json"
    get_or_create_outer_folds(X, y, folds_path=folds_file, n_splits=2, random_state=42)

    rf_pipe = make_model_pipeline(
        build_random_forest_classifier(n_estimators=20, random_state=42),
        scale=False,
        random_state=42,
    )

    noise_df = evaluate_noise_robustness(rf_pipe, X, y, noise_levels=(0.0, 0.1), folds_path=folds_file)
    miss_df = evaluate_missingness_robustness(rf_pipe, X, y, missing_rates=(0.0, 0.1), folds_path=folds_file)
    size_df = evaluate_training_size_sensitivity(rf_pipe, X, y, train_fractions=(0.5, 1.0), folds_path=folds_file)
    assert len(noise_df) == 4
    assert len(miss_df) == 4
    assert len(size_df) == 4

    rf_pipe.fit(X.iloc[:400], y.iloc[:400])
    perm_df = compute_permutation_importance(rf_pipe, X.iloc[400:], y.iloc[400:], n_repeats=3)
    shap_df, shap_vals = compute_shap_importance(
        rf_pipe, X.iloc[:100], X.iloc[400:410], max_background=15, max_explain=5, nsamples=30
    )
    lime_df = compute_lime_local_explanation(
        rf_pipe, X.iloc[:100], X.iloc[400], num_features=5, num_samples=100
    )

    assert len(perm_df) == 30
    assert shap_vals.shape == (5, 30)
    assert len(shap_df) == 30
    assert len(lime_df) == 5


def test_all_ensemble_and_stacking_builders_fit_and_predict() -> None:
    X, y = load_wdbc()
    X_sub, y_sub = X.iloc[:100], y.iloc[:100]
    base_fast = [
        ("ann", TorchANNClassifier(hidden_layer_sizes=(8,), max_epochs=8, random_state=42)),
        ("rf", build_random_forest_classifier(n_estimators=10, random_state=42)),
        ("xgb", build_xgboost_classifier(n_estimators=10, random_state=42)),
    ]

    builders = [
        build_bagging_classifier(n_estimators=10, random_state=42),
        build_random_forest_classifier(n_estimators=10, random_state=42),
        build_extra_trees_classifier(n_estimators=10, random_state=42),
        build_adaboost_classifier(n_estimators=10, random_state=42),
        build_gradient_boosting_classifier(n_estimators=10, random_state=42),
        build_xgboost_classifier(n_estimators=10, random_state=42),
        build_voting_ensemble(estimators=base_fast, random_state=42),
        build_stacking_lr_ensemble(estimators=base_fast, cv=2, random_state=42),
        build_stacking_ann_ensemble(estimators=base_fast, cv=2, meta_hidden_units=(8,), random_state=42),
    ]

    for est in builders:
        pipe = make_model_pipeline(est, scale=True, random_state=42)
        pipe.fit(X_sub, y_sub)
        probs = pipe.predict_proba(X_sub[:10])
        preds = pipe.predict(X_sub[:10])
        assert probs.shape == (10, 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        assert set(preds).issubset({0, 1})

