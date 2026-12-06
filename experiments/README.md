# Member Experiments

Each team member has a standalone Python script (`experiments/<member>_*.py`), a dedicated configuration file in `experiments/configs/`, and an accompanying Kaggle-ready Jupyter notebook in `notebooks/members/`.

All scripts follow the shared protocol:
- Dataset: WDBC loaded via `src/data.py` (`1 = malignant`, `0 = benign`).
- Splits: Identical 5-fold Stratified CV outer folds persisted in `results/folds.json`.
- Leakage prevention: Preprocessing, class-weight estimation, and inner-CV hyperparameter tuning (Optuna / Taguchi / Grid Search) run strictly inside training folds.
- Outputs: Saved automatically to `results/tables/`, `results/figures/`, `results/logs/`, and `results/improvement_log.csv`.

## Running Any Member Experiment

```bash
# Full run (5 outer folds)
python -m experiments.hiba_ann_baseline

# Fast validation run (reduced epochs / trials)
python -m experiments.hiba_ann_baseline --quick
```

| Member | Team | Script | Versions (V0 / V1 / V2) |
| :--- | :--- | :--- | :--- |
| Hiba Chebbi | ANN | `hiba_ann_baseline.py` | Paper ANN / 1-Layer ANN + Optuna / 1-Layer ANN + Dropout & Weight Decay |
| Senda Hajri | ANN | `senda_deep_ann.py` | 2-Layer ANN / 3-Layer ANN / Deep ANN + Dropout + BatchNorm |
| Maram Abedlaadhim | ANN | `maram_cost_sensitive.py` | Cost-Sensitive ANN / ANN + Focal Loss / ANN + Class Weights |
| Sara Essid Tayari | ANN | `sara_taguchi.py` | Taguchi L9 ANN / S/N-Ratio Taguchi ANN / ANN + Grid Search |
| Ala Bouhlila | Ensemble | `ala_bagging.py` | Bagging / Random Forest / Extra Trees |
| Adem Ben Amara | Ensemble | `adem_boosting.py` | AdaBoost / Gradient Boosting / XGBoost |
| Taher Menchawi | Ensemble | `taher_stacking.py` | Voting / Stacking (LR) / Stacking (ANN) |
