"""Common cross-validation evaluation runner, persistence, and improvement logging."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.config import ensure_project_dirs, load_config, set_global_seed
from src.metrics import (
    PRIMARY_METRIC_COLUMNS,
    compute_classification_metrics,
    summarize_fold_metrics,
)
from src.splits import iter_outer_folds

EstimatorFactory = Callable[[pd.DataFrame, pd.Series, int], Tuple[Any, Dict[str, Any]]]


def _get_positive_probabilities(fitted_model: Any, X_test: pd.DataFrame) -> np.ndarray:
    """Extract malignant (class 1) probabilities from a fitted classifier or pipeline."""
    if hasattr(fitted_model, "predict_proba"):
        probs = fitted_model.predict_proba(X_test)
        classes = getattr(fitted_model, "classes_", np.array([0, 1]))
        if 1 in classes:
            pos_idx = int(np.where(classes == 1)[0][0])
            return np.asarray(probs[:, pos_idx], dtype=float)
        return np.asarray(probs[:, -1], dtype=float)

    if hasattr(fitted_model, "decision_function"):
        scores = np.asarray(fitted_model.decision_function(X_test), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))

    preds = np.asarray(fitted_model.predict(X_test), dtype=float)
    return preds


def _upsert_improvement_log(log_path: Path, row: Dict[str, Any]) -> None:
    """Insert or update an experiment summary row in results/improvement_log.csv."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])

    if log_path.is_file() and log_path.stat().st_size > 0:
        existing = pd.read_csv(log_path)
        if "experiment_id" in existing.columns:
            existing = existing[existing["experiment_id"] != row["experiment_id"]]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(log_path, index=False)


def evaluate_model(
    experiment_id: str,
    member: str,
    version: str,
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    model_pipeline: Optional[Any] = None,
    estimator_fn: Optional[EstimatorFactory] = None,
    config_metadata: Optional[Dict[str, Any]] = None,
    folds_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    improvement_log_path: Optional[Union[str, Path]] = None,
    save_results: bool = True,
    random_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate a model pipeline or per-fold factory across all shared outer folds.

    Exactly one of `model_pipeline` (cloned cleanly per fold) or `estimator_fn`
    (receiving only `(X_train, y_train, fold_id)` for nested inner-CV tuning)
    must be provided. Outer test folds are strictly isolated from preprocessing and tuning.
    """
    if (model_pipeline is None) == (estimator_fn is None):
        raise ValueError("Provide exactly one of `model_pipeline` or `estimator_fn`.")

    cfg = load_config()
    root = Path(cfg["_project_root"])
    seed = int(cfg["reproducibility"]["random_seed"]) if random_seed is None else int(random_seed)
    pos_label = int(cfg["evaluation"]["positive_label"])

    dirs = ensure_project_dirs(root)
    base_results = Path(output_dir) if output_dir else dirs["results"]
    tables_dir = base_results / "tables"
    logs_dir = base_results / "logs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_csv = (
        Path(improvement_log_path)
        if improvement_log_path is not None
        else dirs["results"] / "improvement_log.csv"
    )

    fold_records: List[Dict[str, Any]] = []
    oof_records: List[Dict[str, Any]] = []
    per_fold_details: List[Dict[str, Any]] = []
    fitted_pipelines: List[Any] = []

    for fold_id, train_idx, test_idx in iter_outer_folds(X, y, folds_path=folds_path):
        set_global_seed(seed + fold_id)
        X_train = X.iloc[train_idx].copy()
        y_train = y.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_test = y.iloc[test_idx].copy()

        start_time = time.perf_counter()
        fold_extra: Dict[str, Any] = {}
        if model_pipeline is not None:
            estimator = clone(model_pipeline)
            estimator.fit(X_train, y_train)
        else:
            assert estimator_fn is not None
            estimator, fold_extra = estimator_fn(X_train, y_train, fold_id)

        fit_time = time.perf_counter() - start_time
        y_prob = _get_positive_probabilities(estimator, X_test)
        y_pred = np.asarray(estimator.predict(X_test), dtype=int)

        metrics = compute_classification_metrics(
            y_true=y_test.to_numpy(),
            y_pred=y_pred,
            y_prob=y_prob,
            pos_label=pos_label,
        )
        fold_row: Dict[str, Any] = {
            "experiment_id": experiment_id,
            "member": member,
            "version": version,
            "model_name": model_name,
            "fold": fold_id,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "fit_time_sec": round(fit_time, 4),
            **metrics,
        }
        fold_records.append(fold_row)
        per_fold_details.append({"fold": fold_id, **fold_extra})
        fitted_pipelines.append(estimator)

        for idx, yt, yp, ypr in zip(test_idx, y_test.to_numpy(), y_pred, y_prob):
            oof_records.append(
                {
                    "sample_index": int(idx),
                    "fold": fold_id,
                    "y_true": int(yt),
                    "y_pred": int(yp),
                    "y_prob": float(ypr),
                }
            )

    fold_df = pd.DataFrame(fold_records)
    summary_df = summarize_fold_metrics(fold_df)
    oof_df = pd.DataFrame(oof_records).sort_values("sample_index").reset_index(drop=True)

    summary_map = {
        row["metric"]: {"mean": float(row["mean"]), "std": float(row["std"])}
        for _, row in summary_df.iterrows()
    }

    metadata = {
        "experiment_id": experiment_id,
        "member": member,
        "version": version,
        "model_name": model_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "n_folds": int(len(fold_df)),
        "config": config_metadata or {},
        "per_fold_details": per_fold_details,
        "summary_metrics": summary_map,
    }

    saved_paths: Dict[str, str] = {}
    if save_results:
        folds_csv_path = tables_dir / f"{experiment_id}_folds.csv"
        summary_csv_path = tables_dir / f"{experiment_id}_summary.csv"
        oof_csv_path = tables_dir / f"{experiment_id}_oof.csv"
        meta_json_path = logs_dir / f"{experiment_id}_metadata.json"

        fold_df.to_csv(folds_csv_path, index=False)
        summary_df.to_csv(summary_csv_path, index=False)
        oof_df.to_csv(oof_csv_path, index=False)
        with meta_json_path.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, default=str)

        log_row: Dict[str, Any] = {
            "experiment_id": experiment_id,
            "member": member,
            "version": version,
            "model_name": model_name,
            "timestamp_utc": metadata["timestamp_utc"],
            "mean_fit_time_sec": round(float(fold_df["fit_time_sec"].mean()), 4),
        }
        for m in PRIMARY_METRIC_COLUMNS:
            if m in summary_map:
                log_row[f"{m}_mean"] = round(summary_map[m]["mean"], 6)
                log_row[f"{m}_std"] = round(summary_map[m]["std"], 6)

        _upsert_improvement_log(log_csv, log_row)

        saved_paths = {
            "folds_csv": str(folds_csv_path),
            "summary_csv": str(summary_csv_path),
            "oof_csv": str(oof_csv_path),
            "metadata_json": str(meta_json_path),
            "improvement_log": str(log_csv),
        }

    return {
        "experiment_id": experiment_id,
        "fold_metrics": fold_df,
        "summary": summary_df,
        "summary_map": summary_map,
        "oof_predictions": oof_df,
        "metadata": metadata,
        "fitted_pipelines": fitted_pipelines,
        "paths": saved_paths,
    }
