# NYC Payroll ML Pipeline

Production-grade Python package that predicts two tasks on the **NYC Citywide Payroll** dataset:

1. **Job Category** — 10-class classification (Administrative/Clerical, Education, Healthcare, …)
2. **Overtime Risk** — 4-class ordinal classification (No OT, Low, Medium, High)

Five model families are implemented behind a single CLI: **LightGBM**, **Random Forest**, **Logistic Regression**, a **Temporal Multi-Task LSTM**, and a **Wide & Deep + MMoE** network. The repo also ports the full 13-panel exploratory data analysis from the source notebooks.

### Headline results (held-out test set, seed 42)

| Model | Job Category Macro-F1 | Job Category Accuracy | Overtime Risk Macro-F1 | Overtime Risk Accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.610 | 0.852 | 0.662 | 0.823 |
| Temporal LSTM | 0.818 | 0.901 | 0.712 | 0.873 |
| Wide & Deep + MMoE | 0.854 | 0.912 | 0.745 | 0.884 |
| LightGBM | 0.912 | 0.956 | 0.812 | 0.901 |
| Random Forest | **0.924** | **0.987** | **0.834** | **0.912** |

### Winning imbalance strategy per (model, task)

| Model | Job Category | Overtime Risk |
|---|---|---|
| Logistic Regression | SMOTE | SMOTE |
| Random Forest | baseline | balanced class weights |
| LightGBM | balanced class weights | SMOTE |
| Temporal LSTM | class-weighted loss | class-weighted loss |
| Wide & Deep + MMoE | weighted random sampler | weighted random sampler |

---

## End-to-end pipeline

![End-to-end pipeline: raw CSV → cleaning → feature engineering → stratified 80/20 split → classical & deep-learning branches → held-out test set → SHAP explanations](docs/images/pipeline.png)

Raw records are deterministically cleaned, engineered into 29 features, and split stratified by Job Category. The classical branch (LR/RF/LightGBM) runs a 4-strategy imbalance selection followed by 5-fold `GridSearchCV`; the deep branch (LSTM, MMoE) uses 2 imbalance strategies with early stopping. Both branches consume an identical input matrix and are evaluated on the same held-out test set, then explained with SHAP.

---

## Table of contents

- [End-to-end pipeline](#end-to-end-pipeline)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data setup](#data-setup)
- [Running the pipeline](#running-the-pipeline)
- [Reproducibility](#reproducibility)
- [Project design](#project-design)
- [License](#license)

---

## Quick start

```bash
# 1. clone + enter
git clone git@github.com:TarakaramY/nyc-payroll-ml-project.git
cd nyc-payroll-ml-project

# 2. create a virtual environment and install
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. drop the processed CSVs into data/  (see data/README.md)
#    train_processed.csv   and   test_processed.csv   are required

# 4. smoke-test — should print row counts and configured paths
python -m src.main info

# 5. train any model you like
python -m src.main train --model random_forest --target both
```

Model artifacts land in `artifacts/saved_models/`, plots in
`artifacts/plots/`, logs in `artifacts/logs/`.

---

## Repository layout

```
nyc-payroll-ml/
├── README.md                    # this file
├── LICENSE                      # MIT
├── pyproject.toml               # packaging metadata + optional pip-install
├── requirements.txt             # pinned-ish runtime deps
├── .gitignore
│
├── data/                        # CSVs go here (gitignored)
│   └── README.md
│
├── docs/
│   ├── ARCHITECTURE.md          # feature engineering + model architectures
│   └── REPRODUCTION.md          # exact commands, seeds, runtimes
│
├── scripts/
│   └── run_all.sh               # convenience wrapper — train everything
│
└── src/                         # the importable package
    ├── __init__.py
    ├── config.py                # paths, feature lists, hyperparameter grids
    ├── utils.py                 # logging, seeding, timing, device selection
    ├── data_loader.py           # CSV loading, splits, sliding windows
    ├── preprocessing.py         # raw -> 29-feature matrix (PII/leakage/OHE/scaling)
    ├── eda.py                   # 13 EDA analyses from EDA_Model_Strategy.ipynb
    ├── train.py                 # training orchestrators (tree, LSTM, PLE)
    ├── evaluate.py              # metrics, CM, SHAP, OvR ROC, per-class F1, progression
    ├── main.py                  # CLI entry point (`python -m src.main`)
    └── models/
        ├── __init__.py
        ├── tree_models.py       # LightGBM / RF / LR + resamplers
        ├── lstm_model.py        # PyTorch Temporal LSTM (w/ LayerNorm + Xavier init)
        └── mmoe_model.py        # PyTorch Wide & Deep + MMoE (GRN + DCN v2 + PLE experts)
```

---

## Installation

### Prerequisites

- **Python 3.10+** (tested on 3.10 and 3.11)
- **~2 GB RAM free** for tree-based training on the full 890k-row split
- **Optional: CUDA or Apple MPS** for faster LSTM / MMoE training — the code auto-detects the best device

### Install from requirements.txt

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Key dependencies

| Library | Why |
|---|---|
| pandas / numpy | DataFrame + array ops |
| scikit-learn | metrics, pipelines, GridSearchCV |
| imbalanced-learn | SMOTE, RandomUnderSampler inside `ImbPipeline` |
| lightgbm | gradient-boosted decision trees |
| torch | LSTM + MMoE architectures |
| shap | feature importance for tree/linear models |
| matplotlib / seaborn | confusion matrix + diagnostic plots |

---

## Data setup

The CSVs are **not in the repo** (~900 MB total). Download them from the shared Google Drive folder:

**➡ [Google Drive — nyc-payroll-ml datasets](https://drive.google.com/drive/folders/1cMicmK50-cNBlrwhLFtRJYWlE_-A6ONX?usp=sharing)**

Drop the downloaded CSVs into `data/` at the repo root. See [`data/README.md`](data/README.md) for the file-by-file breakdown. Short version:

- **Fast path:** download `train_processed.csv` and `test_processed.csv` into `data/` — enough to train every model.
- **From raw data:** download `Updated_Dataset.csv` into `data/` and run `python -m src.main preprocess` to regenerate the processed splits locally.

---

## Running the pipeline

Every command below is run from the repo root. The CLI supports four verbs: `preprocess`, `train`, `evaluate`, `info`.

### 1. Regenerate processed CSVs

```bash
python -m src.main preprocess
# Optional flags:
#   --raw-path PATH        use a custom raw CSV
#   --output PATH          write full_processed.csv elsewhere
#   --no-splits            skip the 80/20 train/test write
```

### 2. Train a single model

```bash
# Tree-based + linear (--target: category | overtime | both)
python -m src.main train --model lightgbm            --target both
python -m src.main train --model random_forest       --target category
python -m src.main train --model logistic_regression --target overtime

# Deep learning — always multi-task
python -m src.main train --model lstm
python -m src.main train --model mmoe
```

Each tree-model run executes a four-step protocol: (1) strategy selection, (2) 5-fold GridSearchCV, (3) held-out test evaluation, (4) persist fitted pipeline + metadata. Details in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#training-protocol).

### 3. Train everything

```bash
python -m src.main train --model all --target both
# OR
bash scripts/run_all.sh
```

### 4. Evaluate a saved model

```bash
python -m src.main evaluate \
  --model-path artifacts/saved_models/random_forest_Category_Encoded.joblib \
  --target category
```

This prints the classification report, macro-F1 / accuracy, and saves a confusion matrix to `artifacts/plots/`.

### 5. Inspect pipeline state

```bash
python -m src.main info      # row counts + configured paths
python -m src.main --help    # full CLI reference
```

---

## Reproducibility

- All RNGs (Python / NumPy / PyTorch / CUDA) are seeded via
  `src.utils.set_seed(RANDOM_STATE=42)`.
- Train / test split is **stratified on job category** to preserve the
  10-class distribution.
- SMOTE / RandomUnderSampler live **inside** the imblearn pipeline, so they
  are re-fit per CV fold → no synthetic-data leakage into validation.
- `GridSearchCV(refit=True)` re-fits the winning configuration on the full
  training set before test evaluation.
- Deterministic CuDNN is enabled when CUDA is available; the pipeline will
  still run on CPU / Apple MPS with identical results (modulo floating-point
  non-determinism in cuDNN conv primitives).

Exact commands, wall-clock timings, and hardware used to produce the results
in the table above are captured in [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

---

## Project design

### Feature engineering (29 features)

Numeric: `Fiscal Year`, `Regular Hours`, `Regular Gross Paid`, `Total Other Pay`,
`Annualized_Base_Salary`, `Tenure_Years`, `Has_Regular_Hours`, plus log-transforms of the four money/hours columns.

Categorical (one-hot): `Work Location Borough` (6), `Leave Status as of June 30` (5), `Pay Basis` (4).

Aggregate: `Agency_Frequency`, `Agency_AvgOT_Risk`, `Agency_AvgCategory` — per-agency counts and target means that capture agency-level tendencies.

### Target variables

| Column | Cardinality | Source |
|---|---|---|
| `Category_Encoded` | 10 classes | LLM-labeled `Title Description` → job family |
| `Overtime_Risk_Encoded` | 4 ordinal | tertile bins on non-zero `OT Hours` |

Full derivation in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### Models

| Module | Model | Config |
|---|---|---|
| [`models/tree_models.py`](src/models/tree_models.py) | LightGBM / RandomForest / LogisticRegression | 4-step protocol, `ImbPipeline` |
| [`models/lstm_model.py`](src/models/lstm_model.py) | 2-layer LSTM, shared trunk, 2 task heads | seq_len=5, hidden=128, dropout=0.35 |
| [`models/mmoe_model.py`](src/models/mmoe_model.py) | Wide linear + MMoE with shared + task-specific experts per gate | 4 shared + 2 task experts, hidden=192, dropout=0.20, weighted sampler |

---

## License

[MIT](LICENSE). The NYC Citywide Payroll dataset is released by NYC Open Data under its own [terms of use](https://opendata.cityofnewyork.us/overview/#termsofuse).
