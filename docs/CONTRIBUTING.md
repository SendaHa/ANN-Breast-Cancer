# Contributing & Kaggle-to-GitHub Workflow

This guide defines the mandatory Git branching, Kaggle Notebook execution, experiment naming, and Pull Request rules for all 7 members of `ANN-Breast-Cancer-Research`.

---

## 1. Branch Strategy

- **`main`**: Protected integration branch. **Never commit or push directly to `main`.**
- **Member Feature Branches** (one dedicated branch per member):

| Member | Branch Name | Owned Files |
| :--- | :--- | :--- |
| Hiba Chebbi | `feature/hiba-ann` | `experiments/hiba_ann_baseline.py`, `experiments/configs/hiba_ann_baseline.yaml`, `notebooks/members/hiba_ann_baseline.ipynb`, `results/*/hiba_*` |
| Senda Hajri | `feature/senda-ann` | `experiments/senda_deep_ann.py`, `experiments/configs/senda_deep_ann.yaml`, `notebooks/members/senda_deep_ann.ipynb`, `results/*/senda_*` |
| Maram Abedlaadhim | `feature/maram-ann` | `experiments/maram_cost_sensitive.py`, `experiments/configs/maram_cost_sensitive.yaml`, `notebooks/members/maram_cost_sensitive.ipynb`, `results/*/maram_*` |
| Sara Essid Tayari | `feature/sara-taguchi` | `experiments/sara_taguchi.py`, `experiments/configs/sara_taguchi.yaml`, `notebooks/members/sara_taguchi.ipynb`, `results/*/sara_*` |
| Ala Bouhlila | `feature/ala-ensemble` | `experiments/ala_bagging.py`, `experiments/configs/ala_bagging.yaml`, `notebooks/members/ala_bagging.ipynb`, `results/*/ala_*` |
| Adem Ben Amara | `feature/adem-ensemble` | `experiments/adem_boosting.py`, `experiments/configs/adem_boosting.yaml`, `notebooks/members/adem_boosting.ipynb`, `results/*/adem_*` |
| Taher Menchawi | `feature/taher-ensemble` | `experiments/taher_stacking.py`, `experiments/configs/taher_stacking.yaml`, `notebooks/members/taher_stacking.ipynb`, `results/*/taher_*` |

Shared modules (`src/`, `configs/`, `tests/`, `docs/`) may only be edited via coordinated Pull Requests reviewed by the team.

---

## 2. Experiment & Artifact Naming Convention

- **Experiment IDs:** `<member_slug>_v<0|1|2>_<short_descriptor>` (e.g., `hiba_v0_paper_ann`, `sara_v1_sn_taguchi_ann`).
- **Per-version outputs (generated automatically by `src/evaluate.py`):**
  - `results/tables/<experiment_id>_folds.csv`
  - `results/tables/<experiment_id>_summary.csv`
  - `results/tables/<experiment_id>_oof.csv`
  - `results/logs/<experiment_id>_metadata.json`
- **Member comparison outputs:**
  - `results/tables/<member_slug>_comparison.csv`
  - `results/tables/<member_slug>_statistical_tests.csv`
  - `results/figures/<member_slug>_metrics_comparison.png`
  - `results/figures/<member_slug>_roc_confusion.png`

---

## 3. Notebook Requirements

Every notebook in `notebooks/members/` must:
1. Automatically detect whether it is running on **Kaggle** or locally and configure `sys.path`.
2. Import shared modules from `src/` rather than duplicating data loading, folds, or metrics code.
3. Load WDBC using `src.data.load_wdbc()` (verifying `1 = malignant`, `0 = benign`).
4. Run all three assigned versions (`V0`, `V1`, `V2`) cleanly top-to-bottom (`Run All`).
5. Display comparison tables, statistical tests, figures, and XAI / robustness outputs inline.
6. Contain **zero** hardcoded GitHub tokens, passwords, or personal API keys.

---

## 4. Step-by-Step Kaggle-to-GitHub Workflow

> **Important Security Note:** Kaggle does **not** automatically push commits to GitHub. Each member pushes manually from a notebook cell or terminal after authenticating via **Kaggle Secrets**.

### Step 1: Clone the Repository
Inside a Kaggle Notebook (with Internet enabled in Settings) or local terminal:
```bash
git clone https://github.com/<ORG_OR_USER>/ANN-Breast-Cancer-Research.git
cd ANN-Breast-Cancer-Research
```

### Step 2: Create or Checkout Your Member Branch
```bash
git fetch origin
git checkout feature/<your-branch> || git checkout -b feature/<your-branch> origin/main
```

### Step 3: Import the Assigned Notebook into Kaggle
- Upload `notebooks/members/<your_notebook>.ipynb` into a new Kaggle Notebook (or edit the cloned notebook inside `/kaggle/working/ANN-Breast-Cancer-Research/notebooks/members/`).
- Enable **Internet: On** under Kaggle Notebook Settings (if cloning or pushing to GitHub).

### Step 4: Configure Git Credentials Securely Using Kaggle Secrets
In Kaggle: **Add-ons → Secrets → Add Secret**:
- `GITHUB_TOKEN`: A scoped Personal Access Token (`repo` scope only)
- `GIT_USER_NAME`: Your GitHub username
- `GIT_USER_EMAIL`: Your ESPRIT/GitHub email

Load them in Python **without printing them**:
```python
from kaggle_secrets import UserSecretsClient
import subprocess

secrets = UserSecretsClient()
git_user = secrets.get_secret("GIT_USER_NAME")
git_email = secrets.get_secret("GIT_USER_EMAIL")
subprocess.run(["git", "config", "user.name", git_user], check=True)
subprocess.run(["git", "config", "user.email", git_email], check=True)
```
Pass `GITHUB_TOKEN` only at push time in memory (never write it to `.git/config`, `.ipynb`, `.py`, or `.yaml` files).

### Step 5: Run All Notebook Cells
Run the entire notebook (`Run All`) with `QUICK_RUN = False` for final research results, verifying zero errors and complete metric tables.

### Step 6: Save the Notebook with Outputs
Download/export the executed `.ipynb` (with cell outputs preserved) or save directly to `notebooks/members/<your_notebook>.ipynb` inside the cloned directory.

### Step 7: Commit and Push to Your Assigned Branch
Stage **only** your notebook, experiment files, and generated outputs:
```bash
git status
git add notebooks/members/<your_notebook>.ipynb experiments/<your_script>.py experiments/configs/<your_config>.yaml results/tables/<slug>_* results/figures/<slug>_* results/logs/<slug>_* results/improvement_log.csv
git commit -m "feat(<slug>): run V0/V1/V2 experiments and export results"
git push -u origin feature/<your-branch>
```
*(Never use `git push --force` and never overwrite existing commits from teammates.)*

### Step 8: Create a Pull Request
Open a Pull Request on GitHub targeting `main` from `feature/<your-branch>` with:
- Summary of V0, V1, and V2 configurations
- Table of `mean ± std` metrics (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, MCC)
- Key findings from Wilcoxon/McNemar tests and XAI analysis
- Confirmation that `pytest -v` passes and no secrets were committed

### Step 9: Review and Merge into `main`
- At least one teammate reviews the PR for leakage-free protocol compliance and clean diff scope.
- Resolve any merge conflicts on `results/improvement_log.csv` cleanly without deleting other members' rows.
- Use **Squash and merge** or **Create a merge commit** (never force-push `main`).
