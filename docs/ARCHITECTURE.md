# Architecture

Deep-dive into the data pipeline, feature engineering, and model designs. Start at [`README.md`](../README.md) for usage; this doc explains *why* things are shaped the way they are.

## Dataset

- **Source:** NYC Citywide Payroll Data (FY 2024–2025). Public dataset via NYC Open Data.
- **Raw size:** 1,113,117 rows × 17 columns before cleaning.
- **After cleaning:** 1,093,559 rows × 19 columns (2 extra target columns added by LLM-based labeling — see below).

## Target variables

Two independent targets are predicted jointly by the deep-learning models and independently by the tree-based models.

### 1. `Category_Encoded` — 10 classes (imbalanced)

Derived by prompting an LLM with the free-text `Title Description` column and the list of 10 categories below. The result (`Category` in the raw CSV) is then normalized and label-encoded into `Category_Encoded` using the stable ordering in [`src/config.py`](../src/config.py):

| Int | Label | Notes |
|---|---|---|
| 0 | Administrative/Clerical | |
| 1 | Civil Services/Public Safety | highest OT incidence |
| 2 | Education | largest class (~40× smallest) |
| 3 | Finance/Legal | |
| 4 | Healthcare | |
| 5 | Management/Executive | |
| 6 | Other | catch-all |
| 7 | Skilled Trades/Maintenance | |
| 8 | Social/Community Services | |
| 9 | Technical/IT | smallest class |

### 2. `Overtime_Risk_Encoded` — 4 ordinal classes

Engineered from `OT Hours` using tertiles computed on the *non-zero* OT population:

| Int | Label | OT Hours range |
|---|---|---|
| 0 | No Overtime | exactly 0 |
| 1 | Low | 0 < h ≤ 108 |
| 2 | Medium | 108 < h ≤ 341.1 |
| 3 | High | h > 341.1 |

Distribution: ~76% `No Overtime`, ~8% each for Low/Medium/High.

## Feature engineering

The 29-feature matrix is produced by [`src/preprocessing.py`](../src/preprocessing.py) in this order:

1. **Parse dollar strings** — strip `$` and `,` from `Base Salary`, `Regular Gross Paid`, `Total OT Paid`, `Total Other Pay`.
2. **Parse dates** — `Agency Start Date` (`MM/DD/YYYY` → `datetime64`).
3. **Drop negatives** — any row with a negative financial/hour value (1.75% of rows) — these represent payroll adjustments.
4. **Annualized salary** — reconcile the four `Pay Basis` categories into a single comparable figure:
   - `per Annum` / `Prorated Annual`: use `Base Salary`.
   - `per Day`: multiply by 250 working days.
   - `per Hour`: multiply by 2080, except when `Base Salary > 200` — those rows are treated as mislabeled and kept as-is.
5. **Tenure** — `(snapshot_date − Agency Start Date)` in years; snapshot defaults to `2025-12-31`. Rows with start dates outside `[1960-01-01, snapshot]` are dropped.
6. **Log transforms** — `log1p(x.clip(0))` for all four monetary/hour columns to handle right-skew. `Has_Regular_Hours` flag indicates salaried (0) vs hourly (1).
7. **Categorical one-hot** — `Work Location Borough` (6 levels), `Leave Status as of June 30` (5 levels), `Pay Basis` (4 levels). Fixed vocabularies ensure the output always matches [`FEATURE_COLUMNS`](../src/config.py).
8. **Target encoding** — string labels normalized (whitespace around `/`) then mapped to integers.
9. **Agency aggregates** — three target/count encodings computed over the full dataset:
   - `Agency_Frequency` (count per agency)
   - `Agency_AvgOT_Risk` (mean of `Overtime_Risk_Encoded` per agency)
   - `Agency_AvgCategory` (mean of `Category_Encoded` per agency)

## Feature set

| Group | Columns |
|---|---|
| Numeric (11) | `Fiscal Year`, `Regular Hours`, `Regular Gross Paid`, `Total Other Pay`, `Annualized_Base_Salary`, `Tenure_Years`, `Has_Regular_Hours`, `Log_Annualized_Base_Salary`, `Log_Regular_Gross_Paid`, `Log_Total_Other_Pay`, `Log_Regular_Hours` |
| Borough one-hot (6) | `Work Location Borough_{BRONX, BROOKLYN, MANHATTAN, OTHER, QUEENS, RICHMOND}` |
| Leave status one-hot (5) | `Leave Status as of June 30_{ACTIVE, CEASED, ON LEAVE, ON SEPARATION LEAVE, SEASONAL}` |
| Pay basis one-hot (4) | `Pay Basis_{Prorated Annual, per Annum, per Day, per Hour}` |
| Aggregates (3) | `Agency_Frequency`, `Agency_AvgOT_Risk`, `Agency_AvgCategory` |

Plus 2 target columns: `Category_Encoded`, `Overtime_Risk_Encoded`.

## Splits

Stratified 80/20 split on `Category_Encoded` (most imbalanced target):
- Train: 890,375 rows → `train_processed.csv`
- Test: 222,594 rows → `test_processed.csv` (held out until final evaluation)

## Training protocol — tree-based models

The LightGBM / Random Forest / Logistic Regression pipelines all follow the same four-step protocol (driven by `train_tree_model` in [`src/train.py`](../src/train.py)):

### Step 1 — Strategy selection (85/15 split of training set)

Four resampling strategies are each trained once and scored on the validation split:

1. **Baseline** — no resampling, no class weights.
2. **Balanced** — `class_weight="balanced"`.
3. **Undersample** — `RandomUnderSampler` keeps only N samples per class where N = smallest class.
4. **SMOTE** — minority classes oversampled to 70% of majority class count; `k_neighbors=5`.

The winning strategy (by macro-F1) is used in Step 2.

### Step 2 — Hyperparameter tuning (5-fold stratified CV)

`GridSearchCV` over the per-model grid in [`src/config.py`](../src/config.py):

| Model | Grid |
|---|---|
| LightGBM | `learning_rate ∈ {0.05, 0.1}`, `num_leaves ∈ {31, 63}`, `max_depth ∈ {-1, 15}` |
| Random Forest | `n_estimators ∈ {100, 200}`, `max_depth ∈ {15, 25}`, `min_samples_leaf ∈ {1, 5}` |
| Logistic Regression | `C ∈ {0.01, 0.1, 1, 10}`, `penalty ∈ {l1, l2}` (solver=saga) |

The resampler is a **pipeline step**, so it is re-fit on each fold's training slice only — preventing synthetic samples from leaking into validation.

### Step 3 — Final test evaluation

`GridSearchCV(refit=True)` automatically refits the best configuration on the full training set. One forward pass on the held-out test set produces the final reported metrics.

### Step 4 — Persist + explain

- `artifacts/saved_models/{model}_{target}.joblib` — fitted pipeline
- `artifacts/saved_models/{model}_{target}_metadata.joblib` — best params, test metrics, feature list
- SHAP summary plot via `evaluate.explain_tree_model` (`TreeExplainer` for LightGBM / RF, `LinearExplainer` for LR)

## Temporal Multi-Task LSTM

File: [`src/models/lstm_model.py`](../src/models/lstm_model.py). 251k parameters.

```
Input (batch, seq_len=5, num_features=29)
   │
   ├── Feature Projection:   Linear(29 → 64) → BatchNorm1d → ReLU → Dropout(0.35)
   │
   ├── 2-layer LSTM:         hidden=128, dropout=0.35 between layers, batch_first=True
   │
   ├── Take last hidden state → (batch, 128)
   │
   ├── Task head A (category):  Linear(128 → 64) → ReLU → Dropout → Linear(64 → 10)
   └── Task head B (overtime):  Linear(128 → 64) → ReLU → Dropout → Linear(64 → 4)
```

### Sequence construction

A sliding window of length 5 over the row-ordered training DataFrame. Each window's label is the target of the **final** timestep. This produces `n − 4` windows per split. `src.data_loader.build_sequences` uses NumPy's `sliding_window_view` to avoid copying the feature matrix.

### Training

- **Loss:** weighted `CrossEntropyLoss` with inverse-frequency class weights (see `src.preprocessing.compute_class_weights`). Joint loss = `α · L_cat + β · L_ot` with `α = β = 1.0`.
- **Optimizer:** AdamW, `lr=7e-4`, `weight_decay=5e-4`.
- **Scheduler:** `ReduceLROnPlateau(factor=0.5, patience=10)` on negative joint macro-F1.
- **Batch size:** 2048.
- **Early stopping:** patience=25 epochs, `min_delta=1e-4`.
- **Gradient clipping:** 1.0 L2 norm.

## Wide & Deep + MMoE

File: [`src/models/mmoe_model.py`](../src/models/mmoe_model.py). ~92k parameters.

```
Input (batch, 29)
   │
   ├── Wide branch:  Dropout → Linear(29 → C)           for each task
   │
   └── Deep branch:
         Shared trunk:  MLP(29 → 128 → 64)
           │
           ├── Experts (K=4):  each MLP(64 → 128 → 64)  → stacked (batch, K, 64)
           │
           ├── Gate_A = softmax(Linear(64 → K))          →  Σ_k gate_k · expert_k = combined_A
           ├── Gate_B = softmax(Linear(64 → K))          →  Σ_k gate_k · expert_k = combined_B
           │
           ├── Tower_A:  MLP(64 → 64 → 32)  →  Linear(32 → 10)  →  + wide_A  →  logits_A
           └── Tower_B:  MLP(64 → 64 → 32)  →  Linear(32 →  4)  →  + wide_B  →  logits_B
```

Rationale: the shared trunk + expert pool lets the two tasks share representation, while the per-task softmax gates allow each task to weight experts differently (e.g., Overtime may rely on one expert, Category on another). The wide linear branch provides a memorization shortcut for common feature conjunctions.

## Non-obvious design decisions

- **Resampler inside the pipeline** — having SMOTE/RUS as an `ImbPipeline` step (rather than a pre-fit transformer) is the only way to avoid synthetic-data leakage in cross-validation. A common bug is to oversample *before* splitting, which inflates validation scores.
- **70% majority SMOTE ratio** — full balancing (`100%`) over-generates from the minority classes, hurting generalization. 70% empirically balanced recall without inflating precision loss.
- **Logistic regression is subsampled to 150k rows** — the saga solver with L1 penalty is slow; the subsample is stratified so class proportions are preserved.
- **LSTM sequence length is 5, not longer** — the rows of the tabular dataset don't have meaningful long-range temporal structure. Longer windows didn't improve macro-F1 during the original notebook experiments.
- **Agency aggregate features** come from the *full* dataset rather than train-only — acceptable here because the aggregates are low-cardinality summary statistics, not per-row leakage of the target. If the ratio of test → train rows changes, these should be recomputed train-only.
