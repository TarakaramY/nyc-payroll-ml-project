#!/usr/bin/env bash
# Convenience wrapper — trains every model on both targets.
# Run from the repo root: `bash scripts/run_all.sh`

set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== Sanity check ==="
python -m src.main info

echo "=== Exploratory Data Analysis ==="
python -m src.main eda

echo "=== Tree-based + linear pipelines ==="
for model in lightgbm random_forest logistic_regression; do
  python -m src.main train --model "$model" --target both
done

echo "=== Deep learning pipelines ==="
python -m src.main train --model lstm
python -m src.main train --model mmoe

echo "=== Done. Summary written to artifacts/logs/training_summary.json ==="
