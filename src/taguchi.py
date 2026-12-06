"""Taguchi L9 orthogonal array optimization for robust ANN hyperparameter design."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import set_global_seed
from src.metrics import compute_classification_metrics
from src.models import TorchANNClassifier
from src.preprocessing import make_model_pipeline

# Standard Taguchi L9 (3^4) orthogonal array: 9 trials, 4 factors at levels {0, 1, 2}.
L9_ORTHOGONAL_ARRAY: List[List[int]] = [
    [0, 0, 0, 0],
    [0, 1, 1, 1],
    [0, 2, 2, 2],
    [1, 0, 1, 2],
    [1, 1, 2, 0],
    [1, 2, 0, 1],
    [2, 0, 2, 1],
    [2, 1, 0, 2],
    [2, 2, 1, 0],
]

DEFAULT_TAGUCHI_FACTOR_LEVELS: Dict[str, List[Any]] = {
    "hidden_units": [15, 32, 64],
    "learning_rate": [0.0005, 0.001, 0.005],
    "weight_decay": [0.0, 1e-4, 1e-3],
    "activation": ["sigmoid", "relu", "tanh"],
}


def compute_sn_ratio_larger_is_better(values: Sequence[float]) -> float:
    """Compute Taguchi Larger-is-Better Signal-to-Noise ratio: -10 * log10(mean(1 / y^2))."""
    arr = np.clip(np.asarray(values, dtype=float), 1e-6, None)
    return float(-10.0 * np.log10(np.mean(1.0 / (arr ** 2))))


def decode_l9_trial(
    level_indices: Sequence[int],
    factor_levels: Dict[str, List[Any]],
) -> Dict[str, Any]:
    """Map level indices [0..2] of an L9 row to concrete parameter values."""
    factor_names = list(factor_levels.keys())
    if len(level_indices) != len(factor_names):
        raise ValueError(
            f"Expected {len(factor_names)} factor levels, got {len(level_indices)}."
        )
    return {
        name: factor_levels[name][int(idx)]
        for name, idx in zip(factor_names, level_indices)
    }


def _default_ann_from_params(params: Dict[str, Any], random_state: int) -> Any:
    """Instantiate a scaled PyTorch ANN pipeline from Taguchi factor settings."""
    hidden = params["hidden_units"]
    hidden_tuple = (int(hidden),) if isinstance(hidden, int) else tuple(int(h) for h in hidden)
    ann = TorchANNClassifier(
        hidden_layer_sizes=hidden_tuple,
        activation=str(params.get("activation", "relu")),
        learning_rate=float(params.get("learning_rate", 1e-3)),
        weight_decay=float(params.get("weight_decay", 0.0)),
        dropout_rate=float(params.get("dropout_rate", 0.0)),
        max_epochs=int(params.get("max_epochs", 120)),
        batch_size=int(params.get("batch_size", 32)),
        random_state=random_state,
    )
    return make_model_pipeline(ann, scale=True, random_state=random_state)


def run_taguchi_l9_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    factor_levels: Optional[Dict[str, List[Any]]] = None,
    objective: str = "sn_larger_is_better",
    metric: str = "accuracy",
    inner_cv_splits: int = 3,
    random_state: int = 42,
    pipeline_factory: Optional[Callable[[Dict[str, Any], int], Any]] = None,
) -> Dict[str, Any]:
    """Execute Taguchi L9 optimization strictly inside inner CV on training-fold data.

    Args:
        objective: `"mean_accuracy"` (classic mean-performance Taguchi) or
            `"sn_larger_is_better"` (stability-oriented S/N ratio optimization).
        metric: Evaluation metric collected per inner fold (`"accuracy"`, `"f1"`, `"roc_auc"`).
    """
    levels = factor_levels or DEFAULT_TAGUCHI_FACTOR_LEVELS
    factor_names = list(levels.keys())
    if len(factor_names) != 4 or any(len(v) != 3 for v in levels.values()):
        raise ValueError("Taguchi L9 requires exactly 4 factors with 3 levels each.")

    if objective not in {"mean_accuracy", "sn_larger_is_better"}:
        raise ValueError(
            f"Unsupported Taguchi objective '{objective}'. "
            "Choose 'mean_accuracy' or 'sn_larger_is_better'."
        )

    inner_cv = StratifiedKFold(
        n_splits=inner_cv_splits, shuffle=True, random_state=random_state
    )
    splits = list(inner_cv.split(X_train, y_train))
    builder = pipeline_factory or _default_ann_from_params

    trial_rows: List[Dict[str, Any]] = []
    for trial_id, level_row in enumerate(L9_ORTHOGONAL_ARRAY, start=1):
        params = decode_l9_trial(level_row, levels)
        fold_scores: List[float] = []
        fold_f1s: List[float] = []

        for inner_fold_id, (tr_idx, val_idx) in enumerate(splits):
            seed = random_state + trial_id * 10 + inner_fold_id
            set_global_seed(seed)
            pipe = builder(params, seed)
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            y_val = y_train.iloc[val_idx].to_numpy()
            y_pred = pipe.predict(X_train.iloc[val_idx])
            y_prob = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            m = compute_classification_metrics(y_val, y_pred, y_prob=y_prob, pos_label=1)
            fold_scores.append(float(m[metric]))
            fold_f1s.append(float(m["f1"]))

        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
        sn_ratio = compute_sn_ratio_larger_is_better(fold_scores)
        target_value = mean_score if objective == "mean_accuracy" else sn_ratio

        trial_rows.append(
            {
                "trial": trial_id,
                "levels": tuple(level_row),
                **params,
                f"mean_{metric}": mean_score,
                f"std_{metric}": std_score,
                "mean_f1": float(np.mean(fold_f1s)),
                "sn_ratio_db": sn_ratio,
                "objective_score": target_value,
            }
        )

    trials_df = pd.DataFrame(trial_rows)

    # Compute Taguchi Main Effects Table (average response per factor level)
    effect_rows: List[Dict[str, Any]] = []
    optimal_levels: List[int] = []
    for col_idx, factor in enumerate(factor_names):
        best_lvl = 0
        best_resp = -float("inf")
        level_scores: List[float] = []
        for lvl in range(3):
            mask = trials_df["levels"].apply(lambda x, c=col_idx, l=lvl: x[c] == l)
            subset = trials_df[mask]
            mean_resp = float(subset["objective_score"].mean())
            mean_acc = float(subset[f"mean_{metric}"].mean())
            mean_sn = float(subset["sn_ratio_db"].mean())
            level_scores.append(mean_resp)
            effect_rows.append(
                {
                    "factor": factor,
                    "level_index": lvl,
                    "level_value": str(levels[factor][lvl]),
                    f"avg_{metric}": mean_acc,
                    "avg_sn_ratio_db": mean_sn,
                    "avg_objective_score": mean_resp,
                }
            )
            if mean_resp > best_resp:
                best_resp = mean_resp
                best_lvl = lvl
        optimal_levels.append(best_lvl)

    effects_df = pd.DataFrame(effect_rows)
    # Taguchi range (delta = max - min main effect) ranks factor importance
    delta_table = (
        effects_df.groupby("factor")["avg_objective_score"]
        .agg(lambda s: float(s.max() - s.min()))
        .reset_index(name="delta_range")
        .sort_values("delta_range", ascending=False)
        .reset_index(drop=True)
    )
    delta_table["rank"] = np.arange(1, len(delta_table) + 1)

    optimal_params = decode_l9_trial(optimal_levels, levels)
    best_trial_row = trials_df.loc[trials_df["objective_score"].idxmax()].to_dict()

    return {
        "objective": objective,
        "metric": metric,
        "trials_table": trials_df,
        "main_effects_table": effects_df,
        "factor_ranks": delta_table,
        "optimal_levels": optimal_levels,
        "optimal_params": optimal_params,
        "best_observed_trial": best_trial_row,
    }
