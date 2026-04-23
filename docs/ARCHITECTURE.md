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

The 29-feature matrix is produced by [`src/preprocessing.py`](../src/preprocessing.py) in this order (ported 1:1 from `Data_Preprocessing/Data_processing_after_EDA.ipynb`):

1. **Drop spurious `Unnamed: 0`** index carried over from prior `to_csv()`.
2. **Drop PII** — `First Name`, `Last Name`, `Mid Init` (non-generalising, bias risk).
3. **Drop leakage columns** — `OT Hours`, `Total OT Paid`, `Title Description`, `Payroll Number`. See rationale in the notebook markdown (OT Hours directly encodes the overtime target; Title Description was the LLM input that produced Category).
4. **Parse dollar strings** — strip `$` and `,` from `Base Salary`, `Regular Gross Paid`, `Total Other Pay`.
5. **Parse dates** — `Agency Start Date` (`MM/DD/YYYY` → `datetime64`).
6. **Drop negatives** — any row with a negative financial/hour value (~1.75% of rows) — these represent payroll adjustments.
7. **Drop rows with missing targets or categoricals** — preserves targets + core features rather than imputing them.
8. **Median-fill remaining numeric NaNs** — `Base Salary`, `Regular Hours`, `Regular Gross Paid`, `Total Other Pay`.
9. **Annualised salary** — reconcile the four `Pay Basis` categories:
   - `per Annum` / `Prorated Annual`: keep `Base Salary`.
   - `per Day`: multiply by **260** working days (52 × 5).
   - `per Hour`: multiply by **2080** (52 × 40), except when `Base Salary > 200` — those 1,854 rows are mislabelled annual figures and stay as-is.
10. **Tenure** — `(2025-12-31 − Agency Start Date)` in years. Invalid tenures (<0, >65 yrs, NaT) are filled with the median of the valid rows.
11. **`Has_Regular_Hours`** — binary flag separating salaried (0) from hourly/tracked (1).
12. **Drop constant Fiscal Year** — if only one year is present (no-op on the bi-year payload).
13. **Log transforms** — `log1p(x.clip(0))` for `Annualized_Base_Salary`, `Regular Gross Paid`, `Total Other Pay`, and `Regular Hours`.
14. **Rare-borough grouping** — levels below 1% consolidated into `"OTHER"` before one-hot encoding.
15. **One-hot encode** — `Work Location Borough` (6 levels), `Leave Status as of June 30` (5 levels), `Pay Basis` (4 levels).
16. **Agency encoding** — three numeric summaries replace the 154-level `Agency Name`:
    - `Agency_Frequency` — `value_counts(normalize=True)` share.
    - `Agency_AvgOT_Risk` — mean of the ordinal overtime encoding.
    - `Agency_AvgCategory` — mean of the label-encoded category.
17. **Target encoding** — label strings normalised (whitespace around `/`) then mapped to the integers in [`JOB_CATEGORIES`](../src/config.py) / [`OVERTIME_RISK_LEVELS`](../src/config.py).
18. **Drop redundant columns** — `Agency Start Date`, `Base Salary`.
19. **StandardScaler** — fit on the continuous columns only; binary/one-hot/target columns are left unscaled.

Fitted state (medians, rare-borough list, agency maps, scaler params) is captured in :class:`preprocessing.PreprocessingArtifacts` for downstream inspection or to apply the same transform to new data.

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

File: [`src/models/mmoe_model.py`](../src/models/mmoe_model.py). The source notebook uses a shared-plus-task-specific expert layout rather than the classic "shared experts only" MMoE.

```
Input (batch, 29)  →  BatchNorm1d(29)       # no embedding layer — numeric features only
   │
   ├── Wide branch:  Dropout(0.2) → Linear(29 → C)            for each task
   │
   └── Deep branch:
         Experts:
           •  4 SHARED experts:        each MLP(29 → 192 → 192)
           •  2 task-A experts:        each MLP(29 → 192 → 192)
           •  2 task-B experts:        each MLP(29 → 192 → 192)
           │
         Gate_A = softmax(Linear(29 → 4 shared + 2 taskA))
                       → Σ_k gate_k · expert_k = combined_A ∈ R^192
         Gate_B = softmax(Linear(29 → 4 shared + 2 taskB))
                       → Σ_k gate_k · expert_k = combined_B ∈ R^192
           │
         Tower_A:  MLP(192 → 192) → Linear(192 → 10) → + wide_A → logits_A
         Tower_B:  MLP(192 → 192) → Linear(192 →  4) → + wide_B → logits_B
```

**Hyperparameters (from `WideDeep_MMoE_Training.ipynb` cell 4):**

| Param | Value |
|---|---|
| Shared experts | 4 |
| Task-specific experts per task | 2 |
| Expert / tower hidden dim | 192 |
| Dropout | 0.20 |
| Batch size | 4096 |
| Optimizer | AdamW, lr=5e-4 |
| Epochs | up to 100, early-stopped at 46 |
| Class-imbalance handling | Weighted random sampler (power=0.5) + focal loss with capped class weights (cap=5.0) |
| Best resampling strategy | `weighted_sampler` (beat SMOTE, undersampling, and unweighted) |

**Reported test metrics** (final comparison cell in the notebook):

| Task | Macro-F1 | Accuracy |
|---|---|---|
| Job Category | 0.7336 | 0.8628 |
| Overtime Risk | 0.6356 | 0.8208 |

The simplified reference implementation in `src/models/mmoe_model.py` preserves the gating and wide+deep structure but defaults to 4 shared experts with hidden size 128 (see `MMOE_CONFIG` in `src/config.py` — you can bump it to match the notebook exactly by setting `expert_hidden=[192, 192]`, `tower_hidden=[192]`, `num_experts=6`, `deep_dropout=0.20`, `batch_size=4096`, `learning_rate=5e-4`).

**Rationale:** the shared trunk + expert pool lets the two tasks share representation, while the per-task softmax gates allow each task to weight experts differently (Overtime Risk depends heavily on OT-adjacent experts; Job Category on salary/agency experts). The wide linear branch provides a memorization shortcut for common feature conjunctions. The task-specific experts in the notebook's layout give each task exclusive capacity on top of the shared pool.

## Non-obvious design decisions

- **Resampler inside the pipeline** — having SMOTE/RUS as an `ImbPipeline` step (rather than a pre-fit transformer) is the only way to avoid synthetic-data leakage in cross-validation. A common bug is to oversample *before* splitting, which inflates validation scores.
- **70% majority SMOTE ratio** — full balancing (`100%`) over-generates from the minority classes, hurting generalization. 70% empirically balanced recall without inflating precision loss.
- **Logistic regression is subsampled to 150k rows** — the saga solver with L1 penalty is slow; the subsample is stratified so class proportions are preserved.
- **LSTM sequence length is 5, not longer** — the rows of the tabular dataset don't have meaningful long-range temporal structure. Longer windows didn't improve macro-F1 during the original notebook experiments.
- **Agency aggregate features** come from the *full* dataset rather than train-only — acceptable here because the aggregates are low-cardinality summary statistics, not per-row leakage of the target. If the ratio of test → train rows changes, these should be recomputed train-only.
