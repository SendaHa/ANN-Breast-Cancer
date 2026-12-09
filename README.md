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

This section summarizes the experiments conducted for the Senda deep ANN track using the WDBC dataset. Three ANN architectures were evaluated under the project's shared outer-fold evaluation workflow.

### 10.1 Model Architectures

| Version | Architecture |
| :--- | :--- |
| **V0** | 2-layer ANN |
| **V1** | 3-layer ANN |
| **V2** | Deep ANN with Dropout and Batch Normalization |

### 10.2 Model Performance Comparison

The following values are the reported mean metrics from the experiment outputs.

| Model | Accuracy | Malignant Recall | F1-score | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: |
| V0 – 2-layer ANN | 97.54% | 95.29% | 96.62% | 99.44% |
| V1 – 3-layer ANN | 97.72% | 95.76% | 96.89% | 99.51% |
| **V2 – Deep ANN + Dropout + BatchNorm** | **97.89%** | **97.17%** | **97.17%** | **99.60%** |

**Observed result:** V2 achieved the highest reported mean Accuracy, Malignant Recall, F1-score, and ROC-AUC among these three ANN versions.

**Statistical caution:** The available paired statistical test outputs did not establish a statistically significant improvement at the 0.05 significance level. The numerical ranking should therefore not be interpreted as proof that V2 is statistically superior to V0 or V1.

### 10.3 Explainable AI (XAI)

Explainability was evaluated using three complementary techniques:

- **Permutation Feature Importance:** Measures the decrease in model performance after randomly permuting a feature.
- **SHAP:** Estimates each feature's contribution to model predictions.
- **LIME:** Provides a local explanation for an individual prediction.

The leading features reported by the global importance methods were:

| Method | Highest-ranked feature | Reported importance |
| :--- | :--- | ---: |
| Permutation Importance | `concavity_worst` | 0.007206 |
| SHAP | `concavity_worst` | 0.049705 |

For the displayed LIME example (Sample 0), `concavity_worst > 0.39` had a positive weight of `0.216843` for the Malignant class, while `texture_worst <= 21.07` had a negative weight of `-0.194220`.

**Interpretation:** `concavity_worst` was the top-ranked feature in both reported global importance tables. LIME explains only the selected sample and should not be generalized to every patient or prediction.

**Evaluation scope:** The reported XAI analysis used the first outer fold's fitted pipeline and held-out evaluation fold. These explanations are fold-specific rather than a pooled explanation across all outer folds.

### 10.4 Robustness and Stability Analysis

Robustness was evaluated by injecting Gaussian noise, simulating missing feature values, and varying the training-set fraction. The helper functions refit cloned pipelines on each outer training fold and evaluate on the corresponding outer test fold.

#### Gaussian Noise

| Noise level | Mean ROC-AUC | Standard deviation |
| ---: | ---: | ---: |
| 0% | 0.995966 | 0.007931 |
| 5% | 0.995702 | 0.008327 |
| 10% | 0.995502 | 0.008426 |
| 20% | 0.990950 | 0.010945 |

The mean ROC-AUC remained approximately 0.991 at the 20% noise level.

#### Missing Values

| Missing rate | Mean ROC-AUC | Standard deviation |
| ---: | ---: | ---: |
| 0% | 0.995966 | 0.007931 |
| 5% | 0.994772 | 0.008978 |
| 10% | 0.995969 | 0.007184 |
| 20% | 0.993633 | 0.009800 |

The results show relatively stable mean ROC-AUC under the tested missingness rates. Small non-monotonic differences can occur due to fold-level and random variation; they should not be interpreted as evidence that missing values improve model performance.

#### Training-Size Sensitivity

| Training fraction | Mean ROC-AUC | Standard deviation |
| ---: | ---: | ---: |
| 20% | 0.988638 | 0.014205 |
| 40% | 0.994965 | 0.006832 |
| 60% | 0.996631 | 0.005595 |
| 80% | 0.995577 | 0.007656 |
| 100% | 0.995966 | 0.007931 |

Performance was lower when training on only 20% of each outer training fold. The small differences between the 60%, 80%, and 100% settings should be interpreted cautiously and do not establish that a smaller training set is inherently better.

### 10.5 Results and Figures

The experiment outputs are stored in the repository's `results/` directory.

**Tables (`results/tables/`):**

- `senda_comparison.csv`
- `senda_statistical_tests.csv`
- `senda_v0_ann_2layer_folds.csv`
- `senda_v0_ann_2layer_oof.csv`
- `senda_v0_ann_2layer_summary.csv`
- `senda_v1_ann_3layer_folds.csv`
- `senda_v1_ann_3layer_oof.csv`
- `senda_v1_ann_3layer_summary.csv`
- `senda_v2_deep_ann_dropout_bn_folds.csv`
- `senda_v2_deep_ann_dropout_bn_oof.csv`
- `senda_v2_deep_ann_dropout_bn_summary.csv`
- `senda_noise_robustness.csv`
- `senda_missingness_robustness.csv`
- `senda_robustness_training_size.csv`

**Figures (`results/figures/`):**

- `senda_metrics_comparison.png`
- `senda_roc_confusion.png`
- `senda_xai_importance.png`

**Model metadata:**

- `senda_v0_ann_2layer_metadata.json`
- `senda_v1_ann_3layer_metadata.json`
- `senda_v2_deep_ann_dropout_bn_metadata.json`

> File names above reflect the reported GitHub results listing. Check the repository if a particular artifact has been renamed or moved.

### 10.6 Summary

Across the three evaluated architectures, V2 achieved the highest reported mean metrics. The XAI results consistently ranked `concavity_worst` as the leading feature in both Permutation Importance and SHAP. The robustness experiments showed that the evaluated pipeline retained a high mean ROC-AUC under the tested noise, missingness, and training-size conditions.

These findings describe the experiments conducted on the WDBC dataset. They do not establish clinical readiness or replace independent external validation.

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
