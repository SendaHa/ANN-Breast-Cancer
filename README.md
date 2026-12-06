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
  - Accuracy, Precision, Recall (Sensitivity), Specificity, F1-score, ROC-AUC, PR-AUC, Matthews Correlation Coefficient (MCC)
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

# 3. Install core dependencies (or requirements-notebook.txt for local Jupyter)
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
    TorchANNClassifier(hidden_layer_sizes=(32,), dropout_rate=0.2, max_epochs=100),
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

## 10. Team Member Assignments

| # | Member | Team | Branch | Notebook | Models (V0 / V1 / V2) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Hiba Chebbi** | ANN | `feature/hiba-ann` | `notebooks/members/hiba_ann_baseline.ipynb` | Paper ANN reproduction; 1-layer ANN + Optuna; 1-layer ANN + Dropout / Weight Decay |
| 2 | **Senda Hajri** | ANN | `feature/senda-ann` | `notebooks/members/senda_deep_ann.ipynb` | 2-layer ANN; 3-layer ANN; Deep ANN + Dropout + Batch Normalization |
| 3 | **Maram Abedlaadhim** | ANN | `feature/maram-ann` | `notebooks/members/maram_cost_sensitive.ipynb` | Cost-sensitive ANN; ANN + Focal Loss; ANN + Class Weights |
| 4 | **Sara Essid Tayari** | ANN | `feature/sara-taguchi` | `notebooks/members/sara_taguchi.ipynb` | Taguchi ANN; S/N-ratio Taguchi ANN (original contribution); ANN + Grid Search |
| 5 | **Ala Bouhlila** | Ensemble | `feature/ala-ensemble` | `notebooks/members/ala_bagging.ipynb` | Bagging; Random Forest; Extra Trees |
| 6 | **Adem Ben Amara** | Ensemble | `feature/adem-ensemble` | `notebooks/members/adem_boosting.ipynb` | AdaBoost; Gradient Boosting; XGBoost |
| 7 | **Taher Menchawi** | Ensemble | `feature/taher-ensemble` | `notebooks/members/taher_stacking.ipynb` | Voting; Stacking (Logistic Regression meta); Stacking (ANN meta) |

## 11. Kaggle Workflow & Team Rules

- **Kaggle Execution:** Open `notebooks/00_setup_kaggle.ipynb` or your member notebook under `notebooks/members/`, clone the repository, checkout your assigned `feature/*` branch, configure Git credentials securely using **Kaggle Secrets**, run all cells, and commit outputs to your branch before opening a Pull Request. Full step-by-step instructions are in [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).
- **Team Rules:**
  1. Never push or commit directly to `main`.
  2. Never modify `results/folds.json` or another member's files without team approval.
  3. Never store GitHub PAT tokens, passwords, or secrets in code, notebooks, YAML configs, or Git history.
  4. Never force-push or overwrite another member's branch history.
  5. Always report authentic `mean ± std` metrics generated by `src/evaluate.py`.
