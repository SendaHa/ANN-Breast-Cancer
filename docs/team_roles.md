# Team Roles & Model Distribution (7 Members)

This project follows an exact, fixed workload split across **4 ANN Team members** and **3 Ensemble Team members**. Every member owns 3 progressive versions (`V0 = Baseline`, `V1 = First Improvement`, `V2 = Second Improvement`).

---

## ANN Track (4 Members)

### 1. Hiba Chebbi — 1-Layer Baseline, Paper Reproduction & Regularization
- **Branch:** `feature/hiba-ann`
- **Script / Config:** `experiments/hiba_ann_baseline.py` | `experiments/configs/hiba_ann_baseline.yaml`
- **Notebook:** `notebooks/members/hiba_ann_baseline.ipynb`
- **Models:**
  - `V0`: Paper ANN reproduction (Rahman et al., 2021 — 1 hidden layer, 15 units, Sigmoid)
  - `V1`: 1-layer ANN + Optuna tuning (strictly inner 3-fold CV)
  - `V2`: 1-layer ANN + Dropout + Weight Decay + Early Stopping

### 2. Senda Hajri — Deep ANN Architectures & Normalization
- **Branch:** `feature/senda-ann`
- **Script / Config:** `experiments/senda_deep_ann.py` | `experiments/configs/senda_deep_ann.yaml`
- **Notebook:** `notebooks/members/senda_deep_ann.ipynb`
- **Models:**
  - `V0`: 2-layer ANN `(64, 32)`
  - `V1`: 3-layer ANN `(128, 64, 32)`
  - `V2`: Deep ANN `(128, 64, 32)` + Dropout + Batch Normalization + Weight Decay

### 3. Maram Abedlaadhim — Imbalance-Aware & Cost-Sensitive ANNs
- **Branch:** `feature/maram-ann`
- **Script / Config:** `experiments/maram_cost_sensitive.py` | `experiments/configs/maram_cost_sensitive.yaml`
- **Notebook:** `notebooks/members/maram_cost_sensitive.ipynb`
- **Models:**
  - `V0`: Cost-sensitive ANN (asymmetric FN penalty `fn_cost=3.0`, `fp_cost=1.0`)
  - `V1`: ANN + Binary Focal Loss ($\alpha=0.75, \gamma=2.0$)
  - `V2`: ANN + Balanced Class Weights ($w_{\text{pos}} = N_{\text{benign}} / N_{\text{malignant}}$ per training fold)

### 4. Sara Essid Tayari — Taguchi Design & Systematic Optimization
- **Branch:** `feature/sara-taguchi`
- **Script / Config:** `experiments/sara_taguchi.py` | `experiments/configs/sara_taguchi.yaml`
- **Notebook:** `notebooks/members/sara_taguchi.ipynb`
- **Models:**
  - `V0`: Taguchi L9 ANN (Mean Accuracy objective inside inner CV)
  - `V1`: **S/N-ratio Taguchi ANN (original contribution)** — Larger-is-Better S/N ratio ($-10\log_{10}\overline{1/y^2}$) for cross-fold stability
  - `V2`: ANN + Grid Search (inner CV comparison of computational cost vs. Taguchi L9)

---

## Ensemble Track (3 Members)

### 5. Ala Bouhlila — Bagging & Randomized Tree Ensembles
- **Branch:** `feature/ala-ensemble`
- **Script / Config:** `experiments/ala_bagging.py` | `experiments/configs/ala_bagging.yaml`
- **Notebook:** `notebooks/members/ala_bagging.ipynb`
- **Models:**
  - `V0`: Bagging Classifier
  - `V1`: Random Forest Classifier
  - `V2`: Extra Trees Classifier

### 6. Adem Ben Amara — Boosting Ensembles
- **Branch:** `feature/adem-ensemble`
- **Script / Config:** `experiments/adem_boosting.py` | `experiments/configs/adem_boosting.yaml`
- **Notebook:** `notebooks/members/adem_boosting.ipynb`
- **Models:**
  - `V0`: AdaBoost Classifier
  - `V1`: Gradient Boosting Classifier
  - `V2`: XGBoost Classifier

### 7. Taher Menchawi — Hybrid Voting & Multi-Family Stacking
- **Branch:** `feature/taher-ensemble`
- **Script / Config:** `experiments/taher_stacking.py` | `experiments/configs/taher_stacking.yaml`
- **Notebook:** `notebooks/members/taher_stacking.ipynb`
- **Models:**
  - `V0`: Soft Voting Ensemble (ANN + Random Forest + XGBoost)
  - `V1`: Stacking with Logistic Regression meta-learner
  - `V2`: Stacking with PyTorch ANN meta-learner

---

## Deliverables Expected per Member

1. Executed member notebook saved with outputs on their assigned `feature/*` branch.
2. Exported per-fold CSV, summary CSV, OOF predictions CSV, and metadata JSON in `results/`.
3. Member comparison bar chart, ROC + confusion matrix plot, and pairwise statistical test table.
4. Explainability (Permutation Importance / SHAP / LIME) and robustness commentary for the final report and presentation.
