# Project Plan & Validation Roadmap (Weeks 1–13)

**Institution:** ESPRIT – Tunisia  
**Final Validation:** Week 13

---

## Phase 1 — Setup, Literature Review & Shared Infrastructure (Weeks 1–3)
- Review Rahman et al. (2021, *PeerJ Computer Science* 7:e344) and WDBC dataset specifications.
- Initialize Git repository (`main` branch + 7 member feature branches).
- Finalize `src/` core infrastructure (`data.py`, `preprocessing.py`, `splits.py`, `metrics.py`, `evaluate.py`).
- Generate immutable 5-fold outer CV splits (`results/folds.json`) and validate automated `pytest` tests.

## Phase 2 — Exploratory Data Analysis & Baseline Experiments (Weeks 4–6)
- Complete `01_data_exploration.ipynb` and `02_preprocessing.ipynb`.
- Run `V0` baseline experiments across all 7 members on Kaggle Notebooks and verify clean `improvement_log.csv` tracking.
- Document methodological comparison between MATLAB paper implementation and PyTorch 5-fold CV baseline.

## Phase 3 — Optimization, Deep/Cost-Sensitive ANNs & Ensemble Extensions (Weeks 7–9)
- Execute `V1` and `V2` iterations across all 7 branches:
  - Inner-CV Optuna & Regularization (Hiba)
  - Deep ANN + BatchNorm + Dropout (Senda)
  - Cost-Sensitive, Focal Loss & Class Weights (Maram)
  - Classic Taguchi L9, Original S/N-Ratio Taguchi, and Grid Search (Sara)
  - Bagging / RF / Extra Trees (Ala)
  - AdaBoost / Gradient Boosting / XGBoost (Adem)
  - Soft Voting / Stacking-LR / Stacking-ANN (Taher)
- Merge tested member Pull Requests into `main`.

## Phase 4 — Statistical Comparison, Robustness & Explainability (Weeks 10–11)
- Run `src/compare.py` (Wilcoxon signed-rank and McNemar tests) across top ANN and Ensemble challengers.
- Run `src/robustness.py` (Gaussian noise, MCAR missingness, training size curves).
- Run `src/xai.py` (Permutation Importance, SHAP global summary, LIME local case studies) and curate publication figures in `reports/figures/`.

## Phase 5 — Final Report, Presentation & Week 13 Defense (Weeks 12–13)
- Assemble the final **PDF Technical Report** covering Introduction, Literature Review, Dataset Description, Methodology, Implementation, Experiments, Results & Discussion, Conclusion, and References.
- Prepare the **PowerPoint Presentation (`.pptx`)** covering problem statement, reference study, architecture, experimental comparisons, XAI insights, and conclusions.
- Final verification of `README.md`, `pytest`, clean Git repository, and Week 13 oral validation.
