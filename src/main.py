"""Entry point for the NYC Payroll ML pipeline.

Purpose:
    Provide a single command-line interface that can rebuild the processed
    dataset, train any individual model, train everything, or evaluate saved
    models. Running the module executes the CLI; importing it exposes the
    same verbs as Python functions.

Usage examples
--------------
    # Regenerate Data/full_processed.csv + train/test splits from raw CSV
    python -m src.main preprocess

    # Train the LightGBM pipeline on both tasks
    python -m src.main train --model lightgbm --target category
    python -m src.main train --model lightgbm --target overtime

    # Train every model on both tasks (long running)
    python -m src.main train --model all --target both

    # Train the temporal LSTM
    python -m src.main train --model lstm

    # Evaluate a saved tree model
    python -m src.main evaluate --model-path src/artifacts/saved_models/random_forest_Category_Encoded.joblib
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from .config import (
    PATHS,
    RANDOM_STATE,
    TARGET_JOB_CATEGORY,
    TARGET_OVERTIME_RISK,
    TEST_SIZE,
)
from .data_loader import (
    load_processed_dataset,
    load_processed_splits,
    load_raw_dataset,
    stratified_train_test_split,
)
from .evaluate import evaluate_saved_model
from .preprocessing import run_preprocessing
from .train import persist_summary, train_lstm, train_mmoe, train_tree_model
from .utils import ensure_directories, get_logger, set_seed

logger = get_logger("payroll_ml.main", log_file=PATHS.logs_dir / "pipeline.log")


TARGET_ALIASES = {
    "category": TARGET_JOB_CATEGORY,
    "job": TARGET_JOB_CATEGORY,
    TARGET_JOB_CATEGORY: TARGET_JOB_CATEGORY,
    "overtime": TARGET_OVERTIME_RISK,
    "ot": TARGET_OVERTIME_RISK,
    TARGET_OVERTIME_RISK: TARGET_OVERTIME_RISK,
}

TREE_MODELS = ["lightgbm", "random_forest", "logistic_regression"]
DEEP_MODELS = ["lstm", "mmoe"]


def _resolve_targets(target: str) -> List[str]:
    """Translate a CLI target flag into one or two canonical target columns."""
    if target == "both":
        return [TARGET_JOB_CATEGORY, TARGET_OVERTIME_RISK]
    if target not in TARGET_ALIASES:
        raise ValueError(
            f"Unknown target '{target}'. Choose from {sorted(TARGET_ALIASES)} or 'both'."
        )
    return [TARGET_ALIASES[target]]


def cmd_preprocess(args: argparse.Namespace) -> None:
    """Rebuild ``Data/full_processed.csv`` and the train/test split CSVs."""
    ensure_directories()
    set_seed(RANDOM_STATE)

    raw = load_raw_dataset(args.raw_path)
    processed = run_preprocessing(raw)

    processed_path = Path(args.output or PATHS.full_processed)
    processed.to_csv(processed_path, index=False)
    logger.info("Wrote processed dataset to %s", processed_path)

    if args.write_splits:
        train_df, test_df = stratified_train_test_split(
            processed, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        train_df.to_csv(PATHS.train_processed, index=False)
        test_df.to_csv(PATHS.test_processed, index=False)
        logger.info(
            "Wrote train/test splits to %s and %s",
            PATHS.train_processed,
            PATHS.test_processed,
        )


def cmd_train(args: argparse.Namespace) -> None:
    """Train one or more models based on the CLI flags."""
    ensure_directories()
    set_seed(RANDOM_STATE)

    model = args.model
    target_cli = args.target
    summary: dict = {}

    if model == "all":
        targets = _resolve_targets(target_cli)
        for tree_model in TREE_MODELS:
            for target in targets:
                key = f"{tree_model}__{target}"
                summary[key] = train_tree_model(tree_model, target=target)
        summary["lstm"] = train_lstm()
        summary["mmoe"] = train_mmoe()
    elif model in TREE_MODELS:
        for target in _resolve_targets(target_cli):
            key = f"{model}__{target}"
            summary[key] = train_tree_model(model, target=target)
    elif model == "lstm":
        summary["lstm"] = train_lstm()
    elif model == "mmoe":
        summary["mmoe"] = train_mmoe()
    else:
        raise ValueError(
            f"Unknown model '{model}'. Expected one of {TREE_MODELS + DEEP_MODELS + ['all']}"
        )

    out_path = persist_summary(summary, filename="training_summary.json")
    logger.info("Training summary written to %s", out_path)


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate a persisted tree/linear pipeline on the test split."""
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    splits = load_processed_splits()
    target = TARGET_ALIASES.get(args.target, args.target)
    result = evaluate_saved_model(model_path, splits["test"], target=target)
    logger.info("Evaluation metrics: %s", result["metrics"])


def cmd_eda(args: argparse.Namespace) -> None:
    """Run the 13 EDA analyses from ``EDA_Model_Strategy.ipynb``."""
    from .eda import run_full_eda

    ensure_directories()
    set_seed(RANDOM_STATE)
    df = load_raw_dataset(args.raw_path)
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=RANDOM_STATE)
        logger.info("Sampled %d rows for EDA", args.sample)
    report = run_full_eda(df)
    logger.info("EDA wrote %d artifacts to %s", len(report.artifacts), report.output_dir)


def cmd_info(args: argparse.Namespace) -> None:
    """Print a quick sanity report — dataset sizes and configured paths."""
    ensure_directories()
    if PATHS.full_processed.exists():
        df = load_processed_dataset()
        logger.info("full_processed: %d rows, %d cols", len(df), df.shape[1])
    else:
        logger.info("full_processed not yet generated at %s", PATHS.full_processed)

    if PATHS.train_processed.exists() and PATHS.test_processed.exists():
        splits = load_processed_splits()
        logger.info(
            "train: %d rows, test: %d rows",
            len(splits["train"]),
            len(splits["test"]),
        )

    logger.info("Data dir: %s", PATHS.data_dir)
    logger.info("Saved models dir: %s", PATHS.saved_models_dir)
    logger.info("Checkpoints dir: %s", PATHS.checkpoints_dir)


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser used by ``python -m src.main``."""
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="NYC Payroll multi-task ML pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preprocess", help="Rebuild processed CSVs from raw data")
    p_pre.add_argument("--raw-path", type=Path, default=None,
                       help="Override the raw CSV path")
    p_pre.add_argument("--output", type=Path, default=None,
                       help="Override the processed CSV output path")
    p_pre.add_argument("--write-splits", action="store_true", default=True,
                       help="Also regenerate train_processed.csv / test_processed.csv")
    p_pre.add_argument("--no-splits", dest="write_splits", action="store_false")
    p_pre.set_defaults(func=cmd_preprocess)

    p_train = sub.add_parser("train", help="Train one or more models")
    p_train.add_argument(
        "--model",
        choices=TREE_MODELS + DEEP_MODELS + ["all"],
        required=True,
    )
    p_train.add_argument(
        "--target",
        default="both",
        help="category | overtime | both (ignored for lstm/mmoe which are multi-task)",
    )
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved tree/linear model")
    p_eval.add_argument("--model-path", type=Path, required=True)
    p_eval.add_argument("--target", default="category")
    p_eval.set_defaults(func=cmd_evaluate)

    p_info = sub.add_parser("info", help="Print pipeline state / paths")
    p_info.set_defaults(func=cmd_info)

    p_eda = sub.add_parser("eda", help="Run all EDA analyses and write plots/CSVs")
    p_eda.add_argument("--raw-path", type=Path, default=None,
                       help="Override the raw CSV path used for EDA")
    p_eda.add_argument("--sample", type=int, default=None,
                       help="Optional row sample (rows) — speeds up smoke tests")
    p_eda.set_defaults(func=cmd_eda)

    return parser


def main(argv: List[str] | None = None) -> int:
    """Entry point invoked by ``python -m src.main``.

    Parameters
    ----------
    argv:
        Optional argument vector (for testing). Falls back to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code — 0 on success.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:  # pragma: no cover - CLI-level error handling
        logger.exception("Command failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
