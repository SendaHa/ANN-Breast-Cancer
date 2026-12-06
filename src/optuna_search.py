"""Optuna hyperparameter optimization restricted strictly to inner cross-validation."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import set_global_seed
from src.metrics import compute_classification_metrics
from src.models import TorchANNClassifier
from src.preprocessing import make_model_pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


def default_1layer_ann_builder(trial: optuna.Trial, random_state: int) -> Any:
    """Default Optuna search space for Hiba V1 (1-layer ANN + Optuna)."""
    hidden_units = trial.suggest_int("hidden_units", 8, 96, step=8)
    activation = trial.suggest_categorical("activation", ["relu", "sigmoid", "tanh"])
    learning_rate = trial.suggest_float("learning_rate", 3e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    max_epochs = trial.suggest_int("max_epochs", 80, 180, step=20)

    ann = TorchANNClassifier(
        hidden_layer_sizes=(hidden_units,),
        activation=activation,
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_epochs=max_epochs,
        random_state=random_state,
    )
    return make_model_pipeline(ann, scale=True, random_state=random_state)


def build_pipeline_from_params(params: Dict[str, Any], random_state: int = 42) -> Any:
    """Reconstruct a scaled 1-layer TorchANNClassifier pipeline from tuned Optuna parameters."""
    ann = TorchANNClassifier(
        hidden_layer_sizes=(int(params["hidden_units"]),),
        activation=str(params["activation"]),
        learning_rate=float(params["learning_rate"]),
        batch_size=int(params["batch_size"]),
        max_epochs=int(params["max_epochs"]),
        dropout_rate=float(params.get("dropout_rate", 0.0)),
        weight_decay=float(params.get("weight_decay", 0.0)),
        random_state=random_state,
    )
    return make_model_pipeline(ann, scale=True, random_state=random_state)


def run_optuna_inner_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 15,
    inner_cv_splits: int = 3,
    scoring: str = "roc_auc",
    random_state: int = 42,
    trial_pipeline_fn: Optional[Callable[[optuna.Trial, int], Any]] = None,
) -> Dict[str, Any]:
    """Run Optuna hyperparameter tuning strictly on outer-training data via inner Stratified K-Fold."""
    inner_cv = StratifiedKFold(
        n_splits=inner_cv_splits, shuffle=True, random_state=random_state
    )
    splits = list(inner_cv.split(X_train, y_train))
    builder = trial_pipeline_fn or default_1layer_ann_builder

    trial_logs: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        scores: List[float] = []
        for inner_fold, (tr_idx, val_idx) in enumerate(splits):
            seed = random_state + trial.number * 10 + inner_fold
            set_global_seed(seed)
            pipe = builder(trial, seed)
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])

            y_val = y_train.iloc[val_idx].to_numpy()
            y_pred = pipe.predict(X_train.iloc[val_idx])
            y_prob = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            m = compute_classification_metrics(y_val, y_pred, y_prob=y_prob, pos_label=1)
            scores.append(float(m[scoring]))

        mean_score = float(np.mean(scores))
        trial_logs.append({"trial": trial.number, **trial.params, scoring: mean_score})
        return mean_score

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return {
        "best_params": dict(study.best_params),
        "best_value": float(study.best_value),
        "scoring": scoring,
        "n_trials": n_trials,
        "trials_df": pd.DataFrame(trial_logs),
        "study": study,
    }
