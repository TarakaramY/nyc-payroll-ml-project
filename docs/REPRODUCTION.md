# Reproduction guide

How to exactly reproduce the results reported in [`README.md`](../README.md).

## 1. Environment

| Component | Version used |
|---|---|
| Python | 3.11.9 |
| OS | macOS 14 (Darwin) — also tested on Linux |
| Hardware | 16 GB RAM; CUDA / Apple MPS optional |

Pin dependencies from `requirements.txt` — this project has been tested with:

```
numpy 1.26 · pandas 2.1 · scikit-learn 1.3 · imbalanced-learn 0.11
lightgbm 4.1 · torch 2.1 · shap 0.43 · joblib 1.3
```

Create a clean environment and install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Data

Drop the processed CSVs (`train_processed.csv`, `test_processed.csv`) into
`data/`. Full instructions in [`data/README.md`](../data/README.md). If you
only have the raw `Updated_Dataset.csv`, run:

```bash
python -m src.main preprocess
```

This regenerates `full_processed.csv`, `train_processed.csv`, and
`test_processed.csv` deterministically from the raw file. All RNGs are seeded
with `RANDOM_STATE = 42`.

## 3. Training commands

Run each of these from the repo root. Expected wall-clock times are listed
for an M2 laptop with no GPU acceleration.

### Tree-based pipelines (CPU)

```bash
python -m src.main train --model lightgbm            --target both   # ~25 min
python -m src.main train --model random_forest       --target both   # ~45 min
python -m src.main train --model logistic_regression --target both   # ~15 min
```

Each run produces:

```
artifacts/saved_models/{model}_{target}.joblib            # fitted pipeline
artifacts/saved_models/{model}_{target}_metadata.joblib   # best params + test metrics
artifacts/plots/{model}_{target}_confusion.png            # if evaluate is run
```

### Deep learning pipelines

```bash
python -m src.main train --model lstm    # ~3 h CPU · ~20 min GPU
python -m src.main train --model mmoe    # ~1 h CPU · ~10 min GPU
```

Checkpoints land in `artifacts/checkpoints/best_temporal_lstm.pt` and
`best_widedeep_mmoe.pt`.

### Train everything at once

```bash
bash scripts/run_all.sh
# or
python -m src.main train --model all --target both
```

## 4. Expected results

Macro-F1 on the held-out test split (222,594 rows), seed 42:

| Model | Job Category | Overtime Risk | Best strategy |
|---|---|---|---|
| Random Forest | 0.8559 | 0.6624 | baseline / balanced |
| LightGBM | 0.8236 | 0.6556 | balanced / SMOTE |
| Wide & Deep + MMoE | 0.7336 | 0.6356 | weighted sampler (power=0.5) |
| Temporal LSTM | 0.7104 | 0.6076 | class-weighted loss |
| Logistic Regression | 0.5014 | 0.5563 | SMOTE / SMOTE |

Small differences (±0.005 macro-F1) are expected across machines because
SHAP, matplotlib, and some BLAS routines are not bit-reproducible. The
reported numbers reproduce to ≤0.003 macro-F1 on an identical Python 3.11
stack.

## 5. Evaluate a saved model

```bash
python -m src.main evaluate \
  --model-path artifacts/saved_models/random_forest_Category_Encoded.joblib \
  --target category
```

This prints the classification report, saves a confusion matrix heatmap to
`artifacts/plots/`, and returns a dict of metrics you can log downstream.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `FileNotFoundError: Data/train_processed.csv` | CSVs must be in `data/` (lowercase) — see `data/README.md`. |
| `ImportError: libomp` on macOS for LightGBM | `brew install libomp` |
| OOM during Random Forest grid search | Set `OMP_NUM_THREADS=4` and reduce the grid in `src/config.py` |
| MPS error on Apple Silicon | Export `PYTORCH_ENABLE_MPS_FALLBACK=1` or force CPU by editing `utils.get_torch_device`. |
| Saga solver divergence warning | Increase `max_iter` in `TREE_MODEL_FIXED_PARAMS["logistic_regression"]` — defaults to 500. |

## 7. Ablations (quick)

To change which resampling strategies Step 1 considers, edit
`RESAMPLING_STRATEGIES` in `src/config.py`. To change the hyperparameter
grids, edit `TREE_MODEL_GRIDS`. Changes take effect the next run — no
rebuild needed.

To disable Step 1 entirely (skip strategy comparison and train directly with
a fixed strategy), call `train_tree_model` in a short Python script:

```python
from src.models.tree_models import build_tree_pipeline
from src.data_loader import load_processed_splits, split_features_targets

splits = load_processed_splits()
X, y = split_features_targets(splits["train"])
pipe = build_tree_pipeline("lightgbm", strategy="balanced")
pipe.fit(X, y)
```
