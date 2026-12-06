# Reports Directory

This directory stores curated figures and final academic submission documents for **Project 1 – ANN & Advanced Classification (ESPRIT – Tunisia)**.

## Required Academic Deliverables (Project Validation – Week 13)

1. **Final Project Report (PDF)** covering:
   - **Introduction:** Problem definition, clinical context, motivation, and project objectives.
   - **Literature Review:** Analysis of Rahman et al. (2021) and related ANN/Ensemble breast cancer literature.
   - **Dataset Description:** WDBC characteristics (569 samples, 30 features, 357 benign / 212 malignant).
   - **Methodology:** Justification of PyTorch ANN architectures, Taguchi L9 (Mean & S/N-Ratio), Optuna, cost-sensitive losses, and ensemble/stacking designs.
   - **Implementation:** Shared `src/` pipeline, leak-free preprocessing, reproducible `results/folds.json` splits.
   - **Experiments:** Nested CV protocol, hyperparameter tables, and statistical evaluation design.
   - **Results and Discussion:** `mean ± std` tables (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, MCC), Wilcoxon & McNemar p-values, XAI (SHAP/LIME/Permutation), and robustness curves.
   - **Conclusion:** Key findings, limitations (including MATLAB vs. PyTorch solver/split differences), and future directions.
   - **References:** Scientific papers, UCI dataset, and library documentation.

2. **Final Presentation (PowerPoint `.pptx`)** covering problem statement, literature review, WDBC overview, methodology, architecture, experimental results, and discussion.

3. **Curated Figures (`reports/figures/`)**: Copy final high-resolution plots selected from `results/figures/` here for inclusion in the report and slides.
