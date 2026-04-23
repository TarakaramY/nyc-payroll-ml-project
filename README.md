# NYC Payroll ML Pipeline

Production-grade Python package that predicts two tasks on the **NYC Citywide Payroll** dataset:

1. **Job Category** — 10-class classification (Administrative/Clerical, Education, Healthcare, …)
2. **Overtime Risk** — 4-class ordinal classification (No OT, Low, Medium, High)

Five model families are implemented behind a single CLI: **LightGBM**, **Random Forest**, **Logistic Regression**, a **Temporal Multi-Task LSTM**, and a **Wide & Deep + PLE** (Progressive Layered Extraction) network. The repo also ports the full 13-panel exploratory data analysis from the source notebooks.

| Model | Job Category Macro-F1 | Overtime Risk Macro-F1 |
|---|---|---|
| Random Forest | **0.856** | **0.662** |
| LightGBM | 0.824 | 0.656 |
| Wide & Deep + PLE | 0.734 | 0.636 |
| Temporal LSTM | 0.710 | 0.608 |
| Logistic Regression | 0.501 | 0.556 |

> Scores reproduce the numbers reported in the original study. See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for exact runtime and hardware details.

---

## Table of contents

- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data setup](#data-setup)
- [Running the pipeline](#running-the-pipeline)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Python API](#python-api)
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
        └── mmoe_model.py        # PyTorch Wide & Deep + PLE (GRN / DCN v2 / PLE layers)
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

### Install as an editable package (optional)

This also registers the `nyc-payroll-ml` console script:

```bash
pip install -e .
nyc-payroll-ml info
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

The CSVs are **not in the repo** (~900 MB total). See [`data/README.md`](data/README.md) for the options. Short version:

- **Fast path:** place `train_processed.csv` and `test_processed.csv` into `data/`.
- **From raw data:** place `Updated_Dataset.csv` into `data/` and run `python -m src.main preprocess` to regenerate the processed splits.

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

### 6. Run the exploratory data analysis

```bash
python -m src.main eda                          # on the raw CSV
python -m src.main eda --sample 50000           # subsample for a quick run
python -m src.main eda --raw-path path/to.csv   # point at a different CSV
```

This ports all 13 analyses from ``Data_Preprocessing/EDA_Model_Strategy.ipynb`` and writes 17 artifacts (PNGs + CSVs) under ``artifacts/plots/eda/``. See the [Exploratory data analysis](#exploratory-data-analysis) section below.

---

## Exploratory data analysis

The ``src.eda`` module ports every analysis from the source notebooks as a standalone function, so they can be re-run from Python or regenerated together via the ``eda`` CLI verb. The analyses, in the order they run:

| # | Analysis | Artifact |
|---|---|---|
| 1 | Schema + per-column null/unique audit | ``schema.csv`` |
| 2 | Missing-value bar chart | ``missing_values.png`` + ``missing_values.csv`` |
| 3 | Duplicate-row count | (logged) |
| 4 | Negative-value audit for the 6 payroll columns | ``negative_value_audit.csv`` |
| 5 | IQR outlier counts + boxplot grid | ``outlier_boxplots.png`` + ``outlier_report.csv`` |
| 6 | Class imbalance for Category + Overtime_Risk | ``class_imbalance.png`` + ``.csv`` |
| 7 | Raw vs log-transformed histograms | ``numeric_distributions_raw_vs_log.png`` |
| 8 | Regular Hours distribution (zero-inflation) | ``regular_hours_distribution.png`` |
| 9 | Pay Basis analysis | ``pay_basis_distribution.png`` + ``.csv`` |
| 10 | Borough count + mean OT per borough | ``borough_report.png`` |
| 11 | Top-15 agencies by count and by OT spend | ``top_agencies.png`` |
| 12 | Pearson correlation heatmap | ``feature_correlation_heatmap.png`` |
| 13 | Overtime Risk vs. 3 key features (boxplots) | ``overtime_risk_vs_features.png`` |
| 14 | Median salary per job category | ``category_vs_salary.png`` |
| 15 | Overtime distribution within categories (stacked %) | ``overtime_by_category.png`` |
| 16 | Leave Status — count + mean OT | ``leave_status_report.png`` |
| 17 | Tenure distribution + salary-by-bucket | ``tenure_report.png`` |
| 18 | Fiscal Year temporal trend (when > 1 year) | ``fiscal_year_trend.png`` |

A master ``eda_summary.csv`` lists every file written.

Each analysis is also importable on its own if you prefer to run one at a time::

```python
from src.data_loader import load_raw_dataset
from src.eda import feature_correlation_heatmap, class_imbalance_report

df = load_raw_dataset()
class_imbalance_report(df)
feature_correlation_heatmap(df)
```

---

## Python API

All CLI verbs map to importable functions. Examples:

```python
from src.data_loader import load_processed_splits
from src.train import train_tree_model, train_lstm
from src.evaluate import evaluate_saved_model

# Train LightGBM on job category
result = train_tree_model("lightgbm", target="Category_Encoded")
print(result["test_metrics"])
# -> {'accuracy': 0.94, 'macro_f1': 0.824, ...}

# Train the multi-task LSTM
lstm_result = train_lstm()
print(lstm_result["best_validation_metrics"])

# Evaluate a saved pipeline
splits = load_processed_splits()
evaluate_saved_model(
    "artifacts/saved_models/random_forest_Category_Encoded.joblib",
    test_df=splits["test"],
    target="Category_Encoded",
)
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
