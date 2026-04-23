"""Dataset loading, train/test splitting, and sequence construction.

Purpose:
    Provide a consistent API for loading the NYC Payroll datasets at every
    stage of the pipeline — raw, cleaned, and fully processed — and for
    producing the 80/20 split used by the tree-based models plus the sliding
    window sequences used by the temporal LSTM.

Typical flow:
    raw CSV  ->  load_raw_dataset
    processed CSV  ->  load_processed_splits -> (X_train, y_train, X_test, y_test)
    LSTM sequences  ->  build_sequences
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    FEATURE_COLUMNS,
    PATHS,
    RANDOM_STATE,
    TARGET_JOB_CATEGORY,
    TARGET_OVERTIME_RISK,
    TEST_SIZE,
)
from .utils import get_logger

logger = get_logger(__name__)


def load_raw_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw (or LLM-labeled) NYC payroll CSV.

    Parameters
    ----------
    path:
        Optional override. Defaults to :data:`PATHS.raw_dataset`
        (``Data/Updated_Dataset.csv``). The first column is an unnamed index
        that is dropped automatically.

    Returns
    -------
    pandas.DataFrame
        Raw rows including ``Base Salary``, ``OT Hours``, ``Agency Start Date``
        (unparsed strings) and the LLM-derived ``Category``/``Overtime_Risk``.

    Example
    -------
    >>> df = load_raw_dataset()
    >>> df.shape
    (1113047, 19)
    """
    path = Path(path) if path is not None else PATHS.raw_dataset
    logger.info("Loading raw dataset from %s", path)
    df = pd.read_csv(path)
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=df.columns[0])
    logger.info("Raw dataset loaded: %d rows, %d cols", len(df), df.shape[1])
    return df


def load_processed_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the fully preprocessed feature matrix with both targets.

    Parameters
    ----------
    path:
        Optional override for the full-processed CSV. Defaults to
        :data:`PATHS.full_processed`.

    Returns
    -------
    pandas.DataFrame
        Rows with :data:`FEATURE_COLUMNS` plus ``Category_Encoded`` and
        ``Overtime_Risk_Encoded``.
    """
    path = Path(path) if path is not None else PATHS.full_processed
    logger.info("Loading processed dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Processed dataset loaded: %d rows, %d cols", len(df), df.shape[1])
    return df


def load_processed_splits(
    train_path: Optional[Path] = None,
    test_path: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Load the persisted train/test splits used by the tree-based pipelines.

    Parameters
    ----------
    train_path, test_path:
        Optional overrides for the CSV locations. Default to the paths under
        ``Data/``.

    Returns
    -------
    dict
        ``{"train": DataFrame, "test": DataFrame}``.

    Example
    -------
    >>> splits = load_processed_splits()
    >>> splits["train"].shape
    (890375, 31)
    """
    train_path = Path(train_path) if train_path is not None else PATHS.train_processed
    test_path = Path(test_path) if test_path is not None else PATHS.test_processed

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    logger.info(
        "Loaded splits: train=%d test=%d",
        len(train_df),
        len(test_df),
    )
    return {"train": train_df, "test": test_df}


def split_features_targets(
    df: pd.DataFrame,
    target: str = TARGET_JOB_CATEGORY,
    feature_columns: Optional[list] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a processed DataFrame into an (X, y) tuple.

    Parameters
    ----------
    df:
        Processed DataFrame that already contains the encoded target columns.
    target:
        Which target column to return — one of ``Category_Encoded`` or
        ``Overtime_Risk_Encoded``.
    feature_columns:
        Optional custom list of feature columns; defaults to the canonical 29
        features in :data:`FEATURE_COLUMNS`.

    Returns
    -------
    (X, y):
        Feature DataFrame and target Series.
    """
    columns = feature_columns or FEATURE_COLUMNS
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected feature columns: {missing}")
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in dataframe")
    return df[columns].copy(), df[target].copy()


def stratified_train_test_split(
    df: pd.DataFrame,
    stratify_col: str = TARGET_JOB_CATEGORY,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a stratified 80/20 split used when regenerating the splits.

    The persisted CSVs (``train_processed.csv``, ``test_processed.csv``) are
    produced by this split on the full processed dataset.

    Parameters
    ----------
    df:
        Processed DataFrame with both targets.
    stratify_col:
        Column used for stratification — defaults to the job-category target
        because it is the most imbalanced.
    test_size:
        Fraction of rows kept as the held-out test set.
    random_state:
        RNG seed for reproducibility.

    Returns
    -------
    (train_df, test_df):
        Two DataFrames summing to the input row count.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[stratify_col],
        random_state=random_state,
    )
    logger.info(
        "Stratified split: train=%d test=%d (test_size=%.2f)",
        len(train_df),
        len(test_df),
        test_size,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_sequences(
    df: pd.DataFrame,
    feature_columns: Optional[list] = None,
    target_columns: Tuple[str, str] = (TARGET_JOB_CATEGORY, TARGET_OVERTIME_RISK),
    sequence_length: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct sliding-window sequences for the temporal LSTM.

    Each window spans ``sequence_length`` consecutive rows of ``df`` and is
    labeled with the targets of the final row in that window — this mirrors
    the logic in ``Temporal_LSTM_Training.ipynb``.

    Parameters
    ----------
    df:
        Temporally-ordered processed DataFrame (order should already be the
        order in which rows were observed).
    feature_columns:
        Columns that form the 29-dimensional feature vector per timestep.
    target_columns:
        Pair of columns ``(category_target, overtime_target)`` used as labels.
    sequence_length:
        Length of each window. Default of 5 matches the notebook.

    Returns
    -------
    (X_seq, y_category, y_overtime):
        - ``X_seq`` of shape ``(n - L + 1, L, n_features)``
        - ``y_category`` of shape ``(n - L + 1,)``
        - ``y_overtime`` of shape ``(n - L + 1,)``

    Example
    -------
    >>> X, y_cat, y_ot = build_sequences(train_df)
    >>> X.shape[1:]
    (5, 29)
    """
    cols = feature_columns or FEATURE_COLUMNS
    if len(df) < sequence_length:
        raise ValueError(
            f"Need at least {sequence_length} rows to build sequences, got {len(df)}"
        )

    features = df[cols].to_numpy(dtype=np.float32)
    y_category = df[target_columns[0]].to_numpy(dtype=np.int64)
    y_overtime = df[target_columns[1]].to_numpy(dtype=np.int64)

    n_windows = len(df) - sequence_length + 1
    # Use numpy stride tricks for a memory-efficient view over the feature matrix
    from numpy.lib.stride_tricks import sliding_window_view

    # sliding_window_view yields shape (n_windows, n_features, L); reorder to (n_windows, L, n_features)
    windows = sliding_window_view(features, window_shape=sequence_length, axis=0)
    windows = windows.transpose(0, 2, 1).copy()

    labels_cat = y_category[sequence_length - 1 :]
    labels_ot = y_overtime[sequence_length - 1 :]

    assert windows.shape[0] == n_windows == labels_cat.shape[0]
    logger.info(
        "Built sequences: shape=%s, n_category_classes=%d, n_overtime_classes=%d",
        windows.shape,
        int(labels_cat.max()) + 1,
        int(labels_ot.max()) + 1,
    )
    return windows, labels_cat, labels_ot


def subsample(
    X: pd.DataFrame,
    y: pd.Series,
    n_samples: int,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Draw a stratified subsample from an (X, y) pair.

    Used by the logistic regression pipeline to keep GridSearchCV tractable.

    Parameters
    ----------
    X, y:
        Feature frame and target series.
    n_samples:
        Target subsample size. If ``n_samples >= len(X)``, returns the input
        unchanged.
    random_state:
        RNG seed.

    Returns
    -------
    (X_sub, y_sub):
        Row-aligned subsample preserving class proportions.
    """
    if n_samples >= len(X):
        return X, y
    X_sub, _, y_sub, _ = train_test_split(
        X,
        y,
        train_size=n_samples,
        stratify=y,
        random_state=random_state,
    )
    logger.info("Subsampled %d -> %d rows for training", len(X), len(X_sub))
    return X_sub.reset_index(drop=True), y_sub.reset_index(drop=True)
