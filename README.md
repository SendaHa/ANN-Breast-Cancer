# WDBC – ANN & Ensemble Learning: Classification, Optimization and Explainability

**Institution:** ESPRIT – Tunisia  
**Track:** Project 1 – Artificial Neural Networks (ANN) & Advanced Classification  
**Repository:** `ANN-Breast-Cancer` ([GitHub](https://github.com/SendaHa/ANN-Breast-Cancer))

---

## 1. Project Introduction

This academic research repository reproduces, benchmarks, and extends breast cancer diagnostic modeling on the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset using a unified, leakage-free evaluation protocol. Seven team members split across two research tracks (**ANN Track** and **Ensemble Track**) systematically evaluate single-layer neural baselines, deep regularized architectures, cost-sensitive/focal objectives, Taguchi Signal-to-Noise orthogonal optimization, bagging/boosting tree ensembles, and hybrid ANN-ensemble stacking models.

## 2. Scientific Reference

- **Primary Reference:**  
  Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., & Usman, O. L. (2021).  
  *"Artificial Neural Network with Taguchi Method for Robust Classification Model to Improve Classification Accuracy of Breast Cancer."*  
  *PeerJ Computer Science*, 7:e344.
  - Article: https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/
  - DOI: `10.7717/peerj-cs.344`

## 3. Dataset Description

- **Name:** Wisconsin Diagnostic Breast Cancer (WDBC)
- **Official Source:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Samples:** 569 fine-needle aspirate (FNA) breast mass biopsies
- **Features:** 30 continuous numerical features (10 cell nuclei descriptors × `mean`, `se`, `worst`)
- **Classes:** Binary classification
  - **`1` = Malignant** (positive class: **212 samples**, 37.26%)
  - **`0` = Benign** (negative class: **357 samples**, 62.74%)

> **Encoding Guarantee:** `src/data.py` loads `data/raw/wdbc.data` (`M -> 1`, `B -> 0`) when available and automatically falls back to `sklearn.datasets.load_breast_cancer()` (explicitly inverting sklearn's `0=malignant, 1=benign` labels) so that `1 = malignant` everywhere.

## 4. Research Goals & Questions

### Goals

1. **Reproduce & Contextualize:** Implement a transparent PyTorch version of the 1-hidden-layer 15-neuron sigmoid ANN from Rahman et al. (2021) under rigorous 5-fold Stratified Cross-Validation.
2. **Optimize & Regularize ANNs:** Compare Taguchi L9 (Mean Accuracy vs. our original S/N-ratio stability contribution), Optuna Bayesian optimization, Grid Search, Dropout, Batch Normalization, and Weight Decay.
3. **Prioritize Clinical Sensitivity:** Investigate Cost-Sensitive Loss, Focal Loss, and Balanced Class Weights to reduce dangerous False Negatives (missed malignancies).
4. **Benchmark Ensembles & Hybrid Stacking:** Compare Bagging, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, XGBoost, Soft Voting, and Stacking (Logistic Regression & ANN meta-learners).
5. **Explainability & Robustness:** Evaluate model stability under Gaussian noise, missingness, and smaller training sets, and interpret predictions via Permutation Importance, SHAP, and LIME.

### Research Questions

- **RQ1:** How does a single-layer 15-neuron sigmoid ANN perform under leak-free 5-fold Stratified CV compared with deeper regularized ANNs?
- **RQ2:** Does Taguchi L9 optimization with a **Larger-is-Better Signal-to-Noise (S/N)** objective yield stronger cross-fold stability than standard mean-accuracy Taguchi or exhaustive Grid Search?
- **RQ3:** To what extent do Cost-Sensitive, Focal Loss, and Class Weights improve Malignant Recall (Sensitivity) without degrading MCC or Specificity?
- **RQ4:** Do tree-based ensembles or hybrid ANN+Tree Stacking architectures significantly outperform standalone ANNs on identical WDBC outer folds (Wilcoxon & McNemar tests)?

## 5. Repository Structure

```text
ANN-Breast-Cancer/
├── README.md
├── requirements.txt
├── requirements-notebook.txt
├── .gitignore
├── configs/
│   └── project_config.yaml
├── data/
│   ├── README.md
│   ├── raw/
│   └── processed/
├── docs/
│   ├── CONTRIBUTING.md
│   ├── protocol.md
│   ├── team_roles.md
│   └── project_plan.md
├── notebooks/
│   ├── 00_setup_kaggle.ipynb
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── members/
│       ├── hiba_ann_baseline.ipynb
│       ├── senda_deep_ann.ipynb
│       ├── maram_cost_sensitive.ipynb
│       ├── sara_taguchi.ipynb
│       ├── ala_bagging.ipynb
│       ├── adem_boosting.ipynb
│       └── taher_stacking.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── splits.py
│   ├── models.py
│   ├── metrics.py
│   ├── evaluate.py
│   ├── compare.py
│   ├── robustness.py
│   ├── taguchi.py
│   ├── optuna_search.py
│   └── xai.py
├── experiments/
│   ├── __init__.py
│   ├── common.py
│   ├── README.md
│   ├── configs/
│   ├── hiba_ann_baseline.py
│   ├── senda_deep_ann.py
│   ├── maram_cost_sensitive.py
│   ├── sara_taguchi.py
│   ├── ala_bagging.py
│   ├── adem_boosting.py
│   └── taher_stacking.py
├── results/
│   ├── figures/
│   ├── tables/
│   ├── logs/
│   └── improvement_log.csv
├── reports/
│   ├── figures/
│   └── README.md
└── tests/
```

## 6. Experimental Protocol & Evaluation Metrics

- **Fixed Random Seed:** `42` across Python, NumPy, and PyTorch (`src/config.py`).
- **Shared Outer Folds:** 5-fold Stratified CV stored permanently in `results/folds.json` (`src/splits.py`). Once generated, folds are **never** silently regenerated.
- **Nested CV:** Optuna, Taguchi L9, and Grid Search execute strictly inside inner 3-fold CV on each outer training fold.
- **Zero Data Leakage:** `SimpleImputer`, `StandardScaler`, and training-fold class weights are fitted exclusively inside training folds via `sklearn`/`imblearn` pipelines.
- **Paper Reproduction Transparency:** Rahman et al. (2021) evaluated MATLAB neural networks on train/val/test partitions (e.g., 70/15/15) and reported 98.8% accuracy. Because we use PyTorch (`Adam`), `StandardScaler`, and unified 5-fold Stratified CV for fair comparison across all 21 models, our V0 baseline reproduces the **1-hidden-layer, 15-neuron sigmoid architecture** rather than claiming identical MATLAB solver/split execution.
- **Required Metrics (`pos_label = 1`, Malignant):**
  - Accuracy, Precision, Recall (Sensitivity), Specificity, F1-score, ROC-AUC, PR-AUC, Matthews Correlation Coefficient (MCC).
- **Reporting Format:** `mean ± std` across 5 outer folds + paired **Wilcoxon signed-rank** and **McNemar** statistical tests (`src/compare.py`).

## 7. Shared Source Modules (`src/`)

| Module | Purpose |
| :--- | :--- |
| `src/config.py` | Root resolution, Kaggle detection, YAML config loading, deterministic seeding |
| `src/data.py` | WDBC loader (`data/raw/wdbc.data` + sklearn fallback), schema validator, UCI downloader |
| `src/preprocessing.py` | Leak-free `SimpleImputer` / `StandardScaler` / `imblearn` pipelines & class weights |
| `src/splits.py` | Persistent shared 5-fold outer CV (`results/folds.json`) & inner 3-fold CV splitter |
| `src/models.py` | `TorchANNClassifier` (PyTorch `sklearn` estimator with Focal/Cost/Weighted losses) + Ensemble builders |
| `src/metrics.py` | Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, MCC + `mean ± std` summaries |
| `src/evaluate.py` | Unified outer-CV evaluator exporting per-fold CSVs, OOF predictions, metadata JSON, and `improvement_log.csv` |
| `src/compare.py` | Paired Wilcoxon signed-rank and McNemar significance tests across shared folds |
| `src/taguchi.py` | Taguchi L9 ($3^4$) orthogonal array search with Mean Accuracy and S/N Ratio objectives |
| `src/optuna_search.py` | Inner-CV Optuna Bayesian hyperparameter optimization |
| `src/robustness.py` | Gaussian noise injection, MCAR missing-value simulation, and training-size sensitivity |
| `src/xai.py` | Permutation importance, SHAP, LIME local explanations, and importance plotting |

## 8. Installation Instructions

```bash
# 1. Clone the repository
git clone https://github.com/SendaHa/ANN-Breast-Cancer.git
cd ANN-Breast-Cancer

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Linux / macOS:
# source .venv/bin/activate

# 3. Install core dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. (Optional) Download raw UCI WDBC files into data/raw/
python -m src.data --download
```

## 9. How to Run Experiments & Tests

### Run a Member Experiment

```bash
# Fast smoke verification
python -m experiments.hiba_ann_baseline --quick

# Full 5-fold research run
python -m experiments.hiba_ann_baseline
python -m experiments.senda_deep_ann
python -m experiments.maram_cost_sensitive
python -m experiments.sara_taguchi
python -m experiments.ala_bagging
python -m experiments.adem_boosting
python -m experiments.taher_stacking
```

### Run Automated Tests

```bash
pytest -v
```

### Test a Custom Model with the Shared Evaluator

```python
from src.data import load_wdbc
from src.models import TorchANNClassifier
from src.preprocessing import make_model_pipeline
from src.evaluate import evaluate_model

X, y = load_wdbc()

pipeline = make_model_pipeline(
    TorchANNClassifier(
        hidden_layer_sizes=(32,),
        dropout_rate=0.2,
        max_epochs=100
    ),
    scale=True,
)

result = evaluate_model(
    experiment_id="custom_test_ann",
    member="Researcher",
    version="V0",
    model_name="Custom 1-Layer ANN",
    X=X,
    y=y,
    model_pipeline=pipeline,
    save_results=False,
)

print(result["summary"])
```

## 10. Senda Hajri – Deep ANN Experimental Results

This section reports the Deep ANN track on the WDBC dataset. Three architectures were tuned with Optuna and evaluated on the project's shared outer folds. The executed notebook is `notebooks/members/senda_deep_ann.ipynb`.

### 10.1 Models and Tuning

| Version | Architecture |
| :--- | :--- |
| **V0** | 2-layer ANN + Optuna |
| **V1** | 3-layer ANN + Optuna |
| **V2** | 3-layer ANN + Dropout + Batch Normalization + Weight Decay + Early Stopping + Optuna |

- **Nested cross-validation:** 5 outer folds, with an inner 3-fold CV on each outer-training fold. The outer test fold is not used during tuning.
- **Search:** Optuna TPE, 20 trials per outer fold and per version, maximizing the inner ROC-AUC.
- **Tuned parameters:** units per layer, activation, learning rate, batch size, number of epochs, weight decay, and dropout rate (V2 only).

### 10.2 Model Performance

Mean ± standard deviation over the 5 outer test folds:

| Model | Accuracy | Precision | Malignant Recall | Specificity |
| :--- | ---: | ---: | ---: | ---: |
| V0: 2-layer ANN + Optuna | 97.19% ± 1.90 | 97.65% ± 2.37 | 94.82% ± 5.35 | 98.60% ± 1.40 |
| V1: 3-layer ANN + Optuna | 97.19% ± 1.57 | 97.20% ± 2.56 | 95.28% ± 4.71 | 98.33% ± 1.53 |
| V2: Deep ANN + Dropout + BatchNorm + Optuna | 97.54% ± 1.90 | 99.07% ± 1.27 | 94.36% ± 5.87 | 99.44% ± 0.77 |

| Model | F1-score | ROC-AUC | PR-AUC | MCC |
| :--- | ---: | ---: | ---: | ---: |
| V0: 2-layer ANN + Optuna | 96.12% ± 2.69 | 99.48% ± 0.90 | 99.37% ± 1.03 | 94.05% ± 4.07 |
| V1: 3-layer ANN + Optuna | 96.15% ± 2.23 | 99.48% ± 0.95 | 99.36% ± 1.12 | 94.05% ± 3.41 |
| V2: Deep ANN + Dropout + BatchNorm + Optuna | 96.56% ± 2.75 | 99.51% ± 0.66 | 99.38% ± 0.74 | 94.84% ± 3.94 |

Predictions pooled over the 5 outer test folds (212 malignant and 357 benign samples):

| Model | Detected cancers (TP) | Missed cancers (FN) | False alarms (FP) | TN |
| :--- | ---: | ---: | ---: | ---: |
| V0 | 201 | 11 | 5 | 352 |
| V1 | 202 | 10 | 6 | 351 |
| V2 | 200 | 12 | 2 | 355 |

**Observed result:** V2 has the highest mean Accuracy, Precision, Specificity, F1-score, ROC-AUC, PR-AUC, and MCC. V1 has the highest mean Malignant Recall. V2 raises the fewest false alarms but misses slightly more cancers than V0 and V1, which matters in a diagnostic setting.

**Statistical caution:** V1 and V2 were each compared with V0 using Wilcoxon signed-rank and McNemar tests. None of the differences is significant at the 0.05 level (smallest p-value: 0.50). With only 5 folds, the two-sided Wilcoxon test cannot reach p < 0.05. V2 should not be presented as statistically superior.

### 10.3 Explainable AI (XAI)

The analysis uses V2, the version with the highest mean ROC-AUC, on the first outer fold.

| Rank | Permutation Importance | Value | SHAP | Mean absolute value |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `concavity_worst` | 0.0038 | `concavity_worst` | 0.0388 |
| 2 | `radius_se` | 0.0037 | `area_mean` | 0.0377 |
| 3 | `smoothness_worst` | 0.0036 | `area_se` | 0.0338 |
| 4 | `area_mean` | 0.0031 | `smoothness_worst` | 0.0333 |
| 5 | `perimeter_se` | 0.0031 | `area_worst` | 0.0264 |

**Interpretation:** `concavity_worst` ranks first with both methods, but the leading features are very close to each other, so the exact order should be read with caution.

**LIME (one test sample):** `area_mean > 761.50` (+0.198) and `area_se > 45.39` (+0.191) push the prediction most strongly towards Malignant, while `fractal_dimension_se > 0.00` (-0.165) pushes it towards Benign. This explains one prediction only.

**Scope:** these explanations describe one fold, not the whole cross-validation.

### 10.4 Robustness

The V2 configuration tuned on the first outer fold was refitted on every outer-training fold and evaluated on the matching test fold. The reference score therefore differs slightly from section 10.2, where each fold has its own tuned parameters.

#### Gaussian Noise

| Noise level | Mean ROC-AUC | Standard deviation |
| ---: | ---: | ---: |
| 0% | 0.9952 | 0.0070 |
| 5% | 0.9953 | 0.0069 |
| 10% | 0.9947 | 0.0084 |
| 20% | 0.9919 | 0.0090 |

#### Missing Values

| Missing rate | Mean ROC-AUC | Standard deviation |
| ---: | ---: | ---: |
| 0% | 0.9952 | 0.0070 |
| 5% | 0.9952 | 0.0058 |
| 10% | 0.9944 | 0.0073 |
| 20% | 0.9934 | 0.0054 |

#### Training-Set Size

| Training fraction | Mean ROC-AUC | Standard deviation |
| ---: | ---: | ---: |
| 20% | 0.9932 | 0.0075 |
| 40% | 0.9933 | 0.0068 |
| 60% | 0.9952 | 0.0054 |
| 80% | 0.9962 | 0.0050 |
| 100% | 0.9952 | 0.0070 |

Mean ROC-AUC stays above 0.99 in every tested condition. The small non-monotonic changes are within fold-to-fold variation and do not mean that noise, missing values, or a smaller training set improve the model.

### 10.5 References, Decision Threshold, and Ablation

#### Simple References

Logistic Regression and Random Forest use scikit-learn default settings and the same 5 outer folds.

| Model | Accuracy | Malignant Recall | F1-score | Missed cancers | False alarms | McNemar p vs V2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 97.37% | 94.36% | 96.33% | 12 | 3 | 1.000 |
| Random Forest | 95.43% | 93.41% | 93.81% | 14 | 12 | 0.031 |
| V0 | 97.19% | 94.82% | 96.12% | 11 | 5 | 0.754 |
| V1 | 97.19% | 95.28% | 96.15% | 10 | 6 | 0.754 |
| V2 | 97.54% | 94.36% | 96.56% | 12 | 2 | - |

V2 makes significantly fewer errors than Random Forest with the McNemar test, but the Wilcoxon test on F1-score does not confirm it (p = 0.062). Logistic Regression is statistically indistinguishable from V2, so the extra complexity of the ANN brings little on this small dataset.

#### Decision Threshold

For each outer fold, the threshold was chosen on inner 3-fold predictions by maximizing the F2-score, which gives more weight to recall. The outer test fold was not used.

| Model | Threshold | Accuracy | Malignant Recall | F1-score | Missed cancers | False alarms | Recall p-value |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0.50 (default) | 97.19% | 94.82% | 96.12% | 11 | 5 | - |
| V0 | tuned (mean 0.33) | 97.37% | 96.22% | 96.44% | 8 | 7 | 0.50 |
| V1 | 0.50 (default) | 97.19% | 95.28% | 96.15% | 10 | 6 | - |
| V1 | tuned (mean 0.26) | 97.19% | 97.17% | 96.27% | 6 | 10 | 0.25 |
| V2 | 0.50 (default) | 97.54% | 94.36% | 96.56% | 12 | 2 | - |
| V2 | tuned (mean 0.34) | 96.67% | 95.76% | 95.56% | 9 | 10 | 1.00 |

Lowering the threshold finds more cancers in all three versions but raises more false alarms. V1 gives the best trade-off: missed cancers fall from 10 to 6 with the same mean Accuracy, while false alarms rise from 6 to 10. The recall gains are not statistically significant with 5 folds.

#### Ablation of Dropout and Batch Normalization

The architecture (128, 64, 32) and every other setting are fixed. Values are means over 3 random seeds and 5 folds.

| Variant | Accuracy | Malignant Recall | F1-score | ROC-AUC | Missed cancers | False alarms | F1 p-value vs neither |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Neither | 97.19% | 95.75% | 96.22% | 99.34% | 9.0 | 7.0 | - |
| Dropout only | 97.31% | 96.23% | 96.39% | 99.46% | 8.0 | 7.3 | 0.625 |
| BatchNorm only | 96.37% | 94.81% | 95.13% | 99.31% | 11.0 | 9.7 | 0.125 |
| Dropout + BatchNorm | 97.13% | 96.38% | 96.15% | 99.53% | 7.7 | 8.7 | 1.000 |

Dropout alone has the highest mean F1-score, and Batch Normalization alone has the lowest. Using both gives the best recall and ROC-AUC. None of the F1 differences is significant, so these are trends only.

### 10.6 Output Files

**Tables (`results/tables/`):**

- `senda_optuna_comparison.csv`
- `senda_optuna_statistical_tests.csv`
- `<experiment_id>_folds.csv`, `<experiment_id>_summary.csv`, and `<experiment_id>_oof.csv`
- `senda_v0_optuna_trials_fold_0.csv` to `senda_v2_optuna_trials_fold_4.csv` (one file per version and outer fold)
- `senda_noise_robustness.csv`
- `senda_missingness_robustness.csv`
- `senda_training_size_robustness.csv`
- `senda_references_comparison.csv`
- `senda_threshold_folds.csv` and `senda_threshold_summary.csv`
- `senda_ablation_runs.csv` and `senda_ablation_summary.csv`

**Figures (`results/figures/`):**

- `senda_optuna_metrics_comparison.png`
- `senda_optuna_roc_confusion.png`
- `senda_xai_importance.png`

**Metadata (`results/logs/`):** `<experiment_id>_metadata.json`, including the best parameters of each fold.

The experiment IDs are `senda_v0_ann_2layer_optuna`, `senda_v1_ann_3layer_optuna`, and `senda_v2_deep_ann_dropout_bn_optuna`.

### 10.7 Summary

The three tuned models perform at a very similar level, with mean Accuracy between 97.19% and 97.54% and mean ROC-AUC around 99.5%. V2 leads on most mean metrics, without a statistically significant difference, and V1 has the best mean Malignant Recall. With a tuned decision threshold, V1 misses 6 cancers out of 212 instead of 10, at the cost of 4 more false alarms. Logistic Regression performs almost as well as the ANNs. These results describe the WDBC dataset only. They do not establish clinical readiness or replace external validation.

## 11. Team Member Assignments

| # | Member | Team | Branch | Notebook | Models (V0 / V1 / V2) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Hiba Chebbi** | ANN | `feature/hiba-ann` | `notebooks/members/hiba_ann_baseline.ipynb` | Paper ANN reproduction; 1-layer ANN + Optuna; 1-layer ANN + Dropout / Weight Decay |
| 2 | **Senda Hajri** | ANN | `feature/senda-ann` | `notebooks/members/senda_deep_ann.ipynb` | 2-layer ANN; 3-layer ANN; Deep ANN + Dropout + Batch Normalization |
| 3 | **Maram Abedlaadhim** | ANN | `feature/maram-ann` | `notebooks/members/maram_cost_sensitive.ipynb` | Cost-sensitive ANN; ANN + Focal Loss; ANN + Class Weights |
| 4 | **Sara Essid Tayari** | ANN | `feature/sara-taguchi` | `notebooks/members/sara_taguchi.ipynb` | Taguchi ANN; S/N-ratio Taguchi ANN (original contribution); ANN + Grid Search |
| 5 | **Ala Bouhlila** | Ensemble | `feature/ala-ensemble` | `notebooks/members/ala_bagging.ipynb` | Bagging; Random Forest; Extra Trees |
| 6 | **Adem Ben Amara** | Ensemble | `feature/adem-ensemble` | `notebooks/members/adem_boosting.ipynb` | AdaBoost; Gradient Boosting; XGBoost |
| 7 | **Taher Menchawi** | Ensemble | `feature/taher-ensemble` | `notebooks/members/taher_stacking.ipynb` | Voting; Stacking (Logistic Regression meta); Stacking (ANN meta) |

## 11.1 Notebook-local GitHub workflow

Each member notebook contains a visible **GitHub Integration** section configured for that member's exact branch. The workflow supports:

- Kaggle Secrets with `GITHUB_TOKEN`
- Google Colab user data with `GITHUB_TOKEN`
- a hidden local `getpass` fallback
- safe repository cloning and existing-repository reuse
- automatic assigned-branch fetch and checkout
- member-specific staging allowlists
- explicit `COMMIT_AND_PUSH = True` activation
- branch verification immediately before push
- PR instructions without automatic merge

The notebooks never hardcode or print tokens. Commit/push remains disabled until the member deliberately enables `COMMIT_AND_PUSH` in their own notebook.

## 12. Team Collaboration Workflow (Kaggle + GitHub)

Cette section décrit le workflow complet et sécurisé pour permettre aux **7 membres de l'équipe** de collaborer sur Kaggle Notebooks et GitHub sans conflit ni fuite de secrets.

### Dépôt GitHub officiel

- **URL du dépôt :** `https://github.com/SendaHa/ANN-Breast-Cancer.git`

### Tableau des branches par membre

| Membre | Équipe | Branche assignée | Notebook membre |
| :--- | :--- | :--- | :--- |
| **Senda Hajri** | ANN | `feature/senda-ann` | `notebooks/members/senda_deep_ann.ipynb` |
| **Hiba Chebbi** | ANN | `feature/hiba-ann` | `notebooks/members/hiba_ann_baseline.ipynb` |
| **Maram Abedlaadhim** | ANN | `feature/maram-ann` | `notebooks/members/maram_cost_sensitive.ipynb` |
| **Sara Essid Tayari** | ANN | `feature/sara-taguchi` | `notebooks/members/sara_taguchi.ipynb` |
| **Ala Bouhlila** | Ensemble | `feature/ala-ensemble` | `notebooks/members/ala_bagging.ipynb` |
| **Adem Ben Amara** | Ensemble | `feature/adem-ensemble` | `notebooks/members/adem_boosting.ipynb` |
| **Taher Menchawi** | Ensemble | `feature/taher-ensemble` | `notebooks/members/taher_stacking.ipynb` |

### 1. Accepter l'invitation GitHub

1. Le propriétaire du dépôt (`SendaHa`) vous envoie une invitation (*Collaborators → Add people*).
2. Ouvrez votre boîte mail (ou vos notifications GitHub) et cliquez sur **Accept invitation**.

### 2. Créer votre Personal Access Token (classic)

Chaque membre doit créer **son propre token** (ne jamais partager le token d'un autre membre) :

1. Sur GitHub, cliquez sur votre avatar → **Settings → Developer settings → Personal access tokens → Tokens (classic)**.
2. Cliquez sur **Generate new token → Generate new token (classic)**.
3. Nommez le token (ex. `kaggle-ann-breast-cancer`), choisissez une durée de validité et cochez uniquement le scope **`repo`**.
4. Copiez immédiatement le token généré.

### 3. Configurer Kaggle Secrets

1. Créez ou importez le notebook [`notebooks/00_setup_kaggle.ipynb`](notebooks/00_setup_kaggle.ipynb) dans Kaggle.
2. Activez **Internet: On** dans le panneau droit (*Settings*).
3. Ouvrez **Add-ons → Secrets → Add Secret**:
   - **Label:** `GITHUB_TOKEN`
   - **Value:** collez votre token personnel.
4. **Cochez la case d'activation** pour autoriser ce notebook à lire `GITHUB_TOKEN`.

### 4. Exécuter le notebook de configuration (`notebooks/00_setup_kaggle.ipynb`)

1. Exécutez la **Section 1** pour détecter l'environnement (`Kaggle` ou `Colab`).
2. Dans la **Section 2**, renseignez votre `SELECTED_MEMBER`, votre propre `GITHUB_USERNAME` et votre propre `GIT_EMAIL`.
3. Exécutez les **Sections 3 à 8** dans l'ordre: le notebook récupère `GITHUB_TOKEN` via `GIT_ASKPASS`, clone/met à jour le dépôt, configure votre identité Git locale, bascule sur votre branche `feature/*`, installe les dépendances manquantes et vérifie `load_wdbc()`, `results/folds.json` et `pytest`.

### 5. Sauvegarder et pousser vos changements

1. Travaillez dans votre notebook assigné sous `notebooks/members/` et vos fichiers `experiments/`.
2. Exécutez la **Section 10** de `notebooks/00_setup_kaggle.ipynb` après avoir personnalisé `COMMIT_MESSAGE`: elle vérifie la branche active, affiche `git status`, bloque tout fichier sensible ou `.ipynb_checkpoints`, crée le commit et pousse uniquement vers `origin <votre-branche>`.

### 6. Ouvrir une Pull Request vers `main`

1. Avant de démarrer un nouveau travail, synchronisez votre branche avec `main` sans écraser vos changements: `git fetch origin && git merge origin/main`.
2. Sur GitHub, créez une Pull Request avec **base = `main`** et **compare = votre branche `feature/...`**.
3. Relisez l'onglet **Files changed** pour vérifier la propreté des modifications.
4. Seul le propriétaire du dépôt (`SendaHa`) ou un relecteur autorisé fusionne la Pull Request dans `main`.

### ⚠️ Avertissements de sécurité et règles d'équipe

- **Ne hardcodez jamais** de token ou mot de passe dans les notebooks, scripts Python, YAML ou messages de commit.
- **N'affichez jamais** `GITHUB_TOKEN` avec `print()` et ne le placez jamais dans l'URL du remote Git.
- **Ne travaillez jamais et ne poussez jamais directement sur `main`.**
- **N'utilisez jamais** `git push --force` et ne modifiez pas les fichiers ou branches d'un autre membre sans accord.
- Consultez [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) pour le détail technique complet.
