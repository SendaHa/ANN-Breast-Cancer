# Experimental Protocol & Anti-Leakage Specification

This document defines the scientific and statistical rules governing all experiments in **ANN-Breast-Cancer-Research**.

---

## 1. Dataset Loading & Target Normalization

- **Source:** Official UCI WDBC (`data/raw/wdbc.data`, 569 rows × 32 columns) or `sklearn.datasets.load_breast_cancer()` fallback.
- **Identifier Removal:** The patient `id` column is dropped before modeling.
- **Canonical Target Encoding:**
  - `1` = **Malignant** (Positive class, 212 samples)
  - `0` = **Benign** (Negative class, 357 samples)
- **Verification:** `src/data.py` validates shape `(569, 30)`, zero missing values, and exact class counts `(357, 212)` on every load. Note that `sklearn` natively encodes `0=malignant, 1=benign`; `src/data.py` explicitly inverts sklearn labels (`1 - target`).

---

## 2. Shared Cross-Validation Folds

- **Outer CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` generated once by `src/splits.py` and saved to `results/folds.json`.
- **Immutability Rule:** If `results/folds.json` exists, `get_or_create_outer_folds()` loads and validates it rather than regenerating it. This guarantees every model across all 7 team members is evaluated on the exact same 5 test partitions.
- **Inner CV:** Hyperparameter optimization (Optuna, Taguchi L9, GridSearchCV) uses `StratifiedKFold(n_splits=3, shuffle=True, ...)` strictly inside each outer training fold `(X_train, y_train)`.

---

## 3. Data Leakage Prevention

1. **Scaler Isolation:** `StandardScaler` is wrapped inside `sklearn.pipeline.Pipeline` (`src/preprocessing.py`) so mean and variance are computed solely on each training fold.
2. **Imputation Isolation:** `SimpleImputer(strategy="median")` fits solely on training folds (critical for missing-value robustness tests).
3. **Class Weight Isolation:** Balanced `pos_weight` ($N_{\text{benign}} / N_{\text{malignant}}$) in `TorchANNClassifier` is computed exclusively from outer-training labels inside `fit()`.
4. **Tuning Isolation:** Outer test fold indices are never inspected during Optuna trial selection, Taguchi S/N main-effects selection, or GridSearchCV scoring.

---

## 4. Paper Reproduction vs. Extended Protocol

- **Original Paper (Rahman et al., 2021):** Evaluated a single-hidden-layer ANN (15 neurons, sigmoid activation) in MATLAB using Taguchi design and train/validation/test data partitions (e.g., 70/15/15), reporting up to 98.8% classification accuracy.
- **Our Implementation (Hiba V0 & Sara V0/V1):**
  - Reproduces the **1-hidden-layer, 15-neuron sigmoid** design (`hiba_v0_paper_ann`) and **Taguchi L9** factor optimization (`sara_v0_taguchi_ann`).
  - Uses **PyTorch Adam** optimization, `StandardScaler` inside folds, and **5-fold Stratified CV** to ensure an apples-to-apples comparison across all 21 models without single-split variance bias.
  - These framework and split differences are explicitly documented; we do not claim identical solver replication of MATLAB's Levenberg-Marquardt implementation.

---

## 5. Evaluation Metrics

All metrics use **`pos_label = 1` (Malignant)** and predicted probabilities `predict_proba(X)[:, 1]`:

| Metric | Definition / Role |
| :--- | :--- |
| **Accuracy** | Overall fraction of correctly classified biopsies |
| **Precision** | $\text{TP} / (\text{TP} + \text{FP})$ — reliability of malignant predictions |
| **Recall (Sensitivity)** | $\text{TP} / (\text{TP} + \text{FN})$ — **clinically critical** detection rate of malignant tumors |
| **Specificity** | $\text{TN} / (\text{TN} + \text{FP})$ — ability to avoid unnecessary alarms on benign masses |
| **F1-score** | Harmonic mean of Precision and Recall |
| **ROC-AUC** | Area under Receiver Operating Characteristic curve across decision thresholds |
| **PR-AUC** | Average Precision across Recall levels (sensitive to positive class performance) |
| **MCC** | Matthews Correlation Coefficient — balanced correlation measure across all 4 confusion matrix cells |

All metrics are aggregated across the 5 outer folds as **`mean ± std`**.

---

## 6. Statistical Model Comparison

Implemented in `src/compare.py`:
- **Wilcoxon Signed-Rank Test:** Non-parametric paired test comparing per-fold scores (`accuracy`, `f1`, `roc_auc`, `mcc`) across identical outer folds ($\alpha = 0.05$).
- **McNemar's Test:** Paired contingency test on out-of-fold predictions (`results/tables/*_oof.csv`) comparing discordant misclassifications (exact binomial test when $n_{01} + n_{10} < 25$; continuity-corrected $\chi^2$ otherwise).
