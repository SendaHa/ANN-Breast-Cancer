"""Shared ANN (PyTorch) and Ensemble model definitions compatible with scikit-learn."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.config import set_global_seed
from src.preprocessing import compute_pos_weight


def _get_activation(name: str) -> nn.Module:
    """Return a PyTorch activation layer matching the given identifier."""
    key = name.lower()
    mapping: Dict[str, Callable[[], nn.Module]] = {
        "relu": nn.ReLU,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported activation '{name}'. Choose from {sorted(mapping.keys())}."
        )
    return mapping[key]()


class _MLPNetwork(nn.Module):
    """Configurable feedforward PyTorch MLP for binary classification logits."""

    def __init__(
        self,
        input_dim: int,
        hidden_layer_sizes: Sequence[int],
        activation: str = "relu",
        dropout_rate: float = 0.0,
        use_batch_norm: bool = False,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_features = input_dim

        for hidden_units in hidden_layer_sizes:
            layers.append(nn.Linear(in_features, int(hidden_units)))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(int(hidden_units)))
            layers.append(_get_activation(activation))
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(p=float(dropout_rate)))
            in_features = int(hidden_units)

        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchANNClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible PyTorch ANN classifier with advanced losses and regularization.

    Supports arbitrary hidden depths, Dropout, BatchNorm1d, L2 weight decay,
    weighted BCE, cost-sensitive asymmetric loss, binary Focal Loss, and optional
    inner-split early stopping.
    """

    def __init__(
        self,
        hidden_layer_sizes: Tuple[int, ...] = (64,),
        activation: str = "relu",
        dropout_rate: float = 0.0,
        use_batch_norm: bool = False,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        max_epochs: int = 150,
        batch_size: int = 32,
        loss_type: str = "bce",
        pos_weight: Optional[float] = None,
        auto_pos_weight: bool = False,
        fn_cost: float = 3.0,
        fp_cost: float = 1.0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        early_stopping: bool = False,
        val_fraction: float = 0.15,
        patience: int = 20,
        decision_threshold: float = 0.5,
        random_state: int = 42,
        device: str = "cpu",
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.loss_type = loss_type
        self.pos_weight = pos_weight
        self.auto_pos_weight = auto_pos_weight
        self.fn_cost = fn_cost
        self.fp_cost = fp_cost
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.early_stopping = early_stopping
        self.val_fraction = val_fraction
        self.patience = patience
        self.decision_threshold = decision_threshold
        self.random_state = random_state
        self.device = device

    def _compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        resolved_pos_weight: Optional[float],
    ) -> torch.Tensor:
        """Compute binary classification loss according to `self.loss_type`."""
        loss_mode = self.loss_type.lower()

        if loss_mode == "bce":
            return nn.functional.binary_cross_entropy_with_logits(logits, targets)

        if loss_mode == "class_weight":
            pw = torch.tensor(
                resolved_pos_weight if resolved_pos_weight is not None else 1.0,
                dtype=logits.dtype,
                device=logits.device,
            )
            return nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)

        if loss_mode == "cost_sensitive":
            per_sample = nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            )
            weights = torch.where(targets > 0.5, float(self.fn_cost), float(self.fp_cost))
            return torch.mean(per_sample * weights)

        if loss_mode == "focal":
            bce = nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            )
            probs = torch.sigmoid(logits)
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
            modulating = torch.pow(torch.clamp(1.0 - p_t, min=1e-6), self.focal_gamma)
            return torch.mean(alpha_t * modulating * bce)

        raise ValueError(
            f"Unsupported loss_type '{self.loss_type}'. "
            "Choose from 'bce', 'class_weight', 'cost_sensitive', or 'focal'."
        )

    def fit(self, X: Any, y: Any) -> "TorchANNClassifier":
        """Train the PyTorch ANN on `(X, y)` using only training-fold statistics."""
        set_global_seed(int(self.random_state))
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).ravel()

        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}.")

        self.classes_ = np.array([0, 1], dtype=int)
        self.n_features_in_ = int(X_arr.shape[1])

        resolved_pos_weight = self.pos_weight
        if self.loss_type.lower() == "class_weight" and self.auto_pos_weight and resolved_pos_weight is None:
            resolved_pos_weight = compute_pos_weight(y_arr.astype(int))
        self.resolved_pos_weight_ = resolved_pos_weight

        X_tr, y_tr = X_arr, y_arr
        X_val, y_val = None, None
        if self.early_stopping and len(y_arr) >= 20 and len(np.unique(y_arr)) == 2:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=float(self.val_fraction), random_state=int(self.random_state)
            )
            tr_idx, val_idx = next(splitter.split(X_arr, y_arr.astype(int)))
            X_tr, y_tr = X_arr[tr_idx], y_arr[tr_idx]
            X_val, y_val = X_arr[val_idx], y_arr[val_idx]

        hidden = tuple(int(h) for h in self.hidden_layer_sizes)
        torch_device = torch.device(self.device)
        self.model_ = _MLPNetwork(
            input_dim=self.n_features_in_,
            hidden_layer_sizes=hidden,
            activation=self.activation,
            dropout_rate=float(self.dropout_rate),
            use_batch_norm=bool(self.use_batch_norm),
        ).to(torch_device)

        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )

        dataset = TensorDataset(
            torch.from_numpy(X_tr),
            torch.from_numpy(y_tr),
        )
        batch_sz = max(2, min(int(self.batch_size), len(X_tr)))
        # Drop last singleton batch when BatchNorm1d is active to avoid 1-sample variance error.
        drop_last = bool(self.use_batch_norm and len(X_tr) % batch_sz == 1 and len(X_tr) > batch_sz)
        generator = torch.Generator().manual_seed(int(self.random_state))
        loader = DataLoader(dataset, batch_size=batch_sz, shuffle=True, drop_last=drop_last, generator=generator)

        self.history_: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        epochs_no_improve = 0

        for _ in range(int(self.max_epochs)):
            self.model_.train()
            epoch_losses: List[float] = []
            for xb, yb in loader:
                xb = xb.to(torch_device)
                yb = yb.to(torch_device)
                optimizer.zero_grad()
                logits = self.model_(xb)
                loss = self._compute_loss(logits, yb, resolved_pos_weight)
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.item()))

            self.history_["train_loss"].append(float(np.mean(epoch_losses)))

            if X_val is not None and y_val is not None:
                self.model_.eval()
                with torch.no_grad():
                    xv = torch.from_numpy(X_val).to(torch_device)
                    yv = torch.from_numpy(y_val).to(torch_device)
                    val_logits = self.model_(xv)
                    val_loss = float(self._compute_loss(val_logits, yv, resolved_pos_weight).item())
                self.history_["val_loss"].append(val_loss)

                if val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= int(self.patience):
                        break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities [P(benign=0), P(malignant=1)]."""
        if not hasattr(self, "model_"):
            raise RuntimeError("TorchANNClassifier must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float32)
        torch_device = torch.device(self.device)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(X_arr).to(torch_device))
            prob_pos = torch.sigmoid(logits).cpu().numpy()
        prob_pos = np.clip(prob_pos, 1e-7, 1.0 - 1e-7)
        prob_neg = 1.0 - prob_pos
        return np.column_stack([prob_neg, prob_pos])

    def predict(self, X: Any) -> np.ndarray:
        """Predict binary labels {0=benign, 1=malignant} using decision_threshold."""
        probs = self.predict_proba(X)[:, 1]
        return (probs >= float(self.decision_threshold)).astype(int)


# ---------------------------------------------------------------------------
# Ensemble Model Builders
# ---------------------------------------------------------------------------

def build_bagging_classifier(
    n_estimators: int = 100,
    max_samples: float = 0.8,
    max_features: float = 1.0,
    max_depth: Optional[int] = None,
    random_state: int = 42,
) -> BaggingClassifier:
    """Build a BaggingClassifier with DecisionTree base estimators (Ala V0)."""
    base = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    return BaggingClassifier(
        estimator=base,
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        random_state=random_state,
        n_jobs=-1,
    )


def build_random_forest_classifier(
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 1,
    class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
    random_state: int = 42,
) -> RandomForestClassifier:
    """Build a RandomForestClassifier (Ala V1)."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1,
    )


def build_extra_trees_classifier(
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 1,
    class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
    random_state: int = 42,
) -> ExtraTreesClassifier:
    """Build an ExtraTreesClassifier (Ala V2)."""
    return ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1,
    )


def build_adaboost_classifier(
    n_estimators: int = 150,
    learning_rate: float = 0.5,
    max_depth: int = 1,
    random_state: int = 42,
) -> AdaBoostClassifier:
    """Build an AdaBoostClassifier with shallow decision stumps (Adem V0)."""
    base = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    return AdaBoostClassifier(
        estimator=base,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state,
    )


def build_gradient_boosting_classifier(
    n_estimators: int = 150,
    learning_rate: float = 0.08,
    max_depth: int = 3,
    subsample: float = 0.85,
    random_state: int = 42,
) -> GradientBoostingClassifier:
    """Build a GradientBoostingClassifier (Adem V1)."""
    return GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        random_state=random_state,
    )


def build_xgboost_classifier(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    reg_lambda: float = 1.0,
    random_state: int = 42,
) -> XGBClassifier:
    """Build an XGBClassifier for binary classification (Adem V2)."""
    return XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )


def _default_stacking_base_estimators(random_state: int = 42) -> List[Tuple[str, Any]]:
    """Create diverse base learners combining ANN, Random Forest, and XGBoost."""
    ann = TorchANNClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        dropout_rate=0.2,
        weight_decay=1e-4,
        max_epochs=120,
        random_state=random_state,
    )
    rf = build_random_forest_classifier(n_estimators=150, random_state=random_state)
    xgb = build_xgboost_classifier(n_estimators=150, random_state=random_state)
    return [("ann", ann), ("rf", rf), ("xgb", xgb)]


def build_voting_ensemble(
    estimators: Optional[List[Tuple[str, Any]]] = None,
    weights: Optional[List[float]] = None,
    random_state: int = 42,
) -> VotingClassifier:
    """Build a soft-voting ensemble over diverse ANN and tree models (Taher V0)."""
    base = estimators if estimators is not None else _default_stacking_base_estimators(random_state)
    return VotingClassifier(estimators=base, voting="soft", weights=weights)


def build_stacking_lr_ensemble(
    estimators: Optional[List[Tuple[str, Any]]] = None,
    cv: int = 3,
    random_state: int = 42,
) -> StackingClassifier:
    """Build a StackingClassifier with Logistic Regression meta-learner (Taher V1)."""
    base = estimators if estimators is not None else _default_stacking_base_estimators(random_state)
    meta = LogisticRegression(max_iter=1000, random_state=random_state)
    return StackingClassifier(
        estimators=base,
        final_estimator=meta,
        cv=cv,
        stack_method="predict_proba",
        passthrough=False,
    )


def build_stacking_ann_ensemble(
    estimators: Optional[List[Tuple[str, Any]]] = None,
    cv: int = 3,
    meta_hidden_units: Tuple[int, ...] = (16, 8),
    random_state: int = 42,
) -> StackingClassifier:
    """Build a StackingClassifier with a PyTorch ANN meta-learner (Taher V2)."""
    base = estimators if estimators is not None else _default_stacking_base_estimators(random_state)
    meta_ann = TorchANNClassifier(
        hidden_layer_sizes=meta_hidden_units,
        activation="relu",
        dropout_rate=0.1,
        weight_decay=1e-4,
        learning_rate=0.005,
        max_epochs=120,
        batch_size=16,
        random_state=random_state,
    )
    return StackingClassifier(
        estimators=base,
        final_estimator=meta_ann,
        cv=cv,
        stack_method="predict_proba",
        passthrough=False,
    )


def clone_estimator(estimator: Any) -> Any:
    """Clone an sklearn-compatible estimator cleanly."""
    return clone(estimator)
