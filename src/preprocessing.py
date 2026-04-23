"""Data cleaning and feature engineering for the NYC Payroll pipeline.

Purpose:
    Consolidate the logic scattered across
    ``Data_Preprocessing/data_preprocessing.ipynb``,
    ``Data_Preprocessing/EDA_Model_Strategy.ipynb`` and
    ``Data_Preprocessing/Data_processing_after_EDA.ipynb`` into composable
    functions. Running :func:`run_preprocessing` on the raw dataset yields the
    exact 29-feature matrix persisted to ``Data/full_processed.csv``.

Pipeline overview:
    1. parse financial dollar-strings, dates, and hour columns
    2. drop rows with negative financials (payroll adjustments)
    3. derive ``Annualized_Base_Salary`` across the four pay bases
    4. derive ``Tenure_Years`` from the agency start date
    5. log-transform skewed monetary and hour columns
    6. one-hot encode categorical columns (Borough, Leave Status, Pay Basis)
    7. encode the two targets (``Category`` -> 10 classes; ``Overtime_Risk``
       -> 4 ordinal classes)
    8. add agency-level aggregate features
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    AGGREGATE_FEATURES,
    FEATURE_COLUMNS,
    JOB_CATEGORIES,
    OVERTIME_RISK_LEVELS,
    RAW_CATEGORY_COL,
    RAW_OVERTIME_COL,
    SNAPSHOT_DATE,
    TARGET_JOB_CATEGORY,
    TARGET_OVERTIME_RISK,
)
from .utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Column-level parsers
# ---------------------------------------------------------------------------

MONEY_COLUMNS: Tuple[str, ...] = (
    "Base Salary",
    "Regular Gross Paid",
    "Total OT Paid",
    "Total Other Pay",
)

CATEGORICAL_COLUMNS: Tuple[str, ...] = (
    "Work Location Borough",
    "Leave Status as of June 30",
    "Pay Basis",
)

# Expected categorical levels — the preprocessor enforces these so the output
# feature columns always match :data:`FEATURE_COLUMNS` regardless of which
# subset of the raw data is being transformed.
CATEGORICAL_LEVELS: Dict[str, Tuple[str, ...]] = {
    "Work Location Borough": (
        "BRONX",
        "BROOKLYN",
        "MANHATTAN",
        "OTHER",
        "QUEENS",
        "RICHMOND",
    ),
    "Leave Status as of June 30": (
        "ACTIVE",
        "CEASED",
        "ON LEAVE",
        "ON SEPARATION LEAVE",
        "SEASONAL",
    ),
    "Pay Basis": (
        "Prorated Annual",
        "per Annum",
        "per Day",
        "per Hour",
    ),
}


def parse_money_column(series: pd.Series) -> pd.Series:
    """Parse a currency-formatted string column into floats.

    Strips ``$`` and ``,`` then coerces to ``float``. Values that cannot be
    parsed become ``NaN`` — the caller decides how to handle them.

    Parameters
    ----------
    series:
        Pandas Series of strings like ``"$1,234.56"`` or already numeric.

    Returns
    -------
    pandas.Series
        Float series aligned with the input index.

    Example
    -------
    >>> parse_money_column(pd.Series(["$1,200.00", "$0.50"]))
    0    1200.0
    1       0.5
    dtype: float64
    """
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan})
        .astype(float)
    )


def parse_agency_start_date(series: pd.Series) -> pd.Series:
    """Parse ``Agency Start Date`` strings (``MM/DD/YYYY``) to ``datetime64``.

    Invalid dates become ``NaT`` and are typically dropped downstream.
    """
    return pd.to_datetime(series, errors="coerce")


# ---------------------------------------------------------------------------
# Core cleaning & feature engineering steps
# ---------------------------------------------------------------------------

def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the initial cleaning steps from ``data_preprocessing.ipynb``.

    Drops rows with missing Title Description or Work Location Borough,
    parses monetary columns and the agency start date, and coerces
    ``Regular Hours`` to float.

    Parameters
    ----------
    df:
        Raw NYC payroll DataFrame.

    Returns
    -------
    pandas.DataFrame
        Cleaned DataFrame with correct dtypes. Row count may be smaller.
    """
    df = df.copy()
    before = len(df)
    df = df.dropna(subset=["Title Description", "Work Location Borough"])
    logger.info("Dropped %d rows missing title/borough", before - len(df))

    for col in MONEY_COLUMNS:
        if col in df.columns:
            df[col] = parse_money_column(df[col])

    if "Regular Hours" in df.columns:
        df["Regular Hours"] = pd.to_numeric(df["Regular Hours"], errors="coerce")
    if "OT Hours" in df.columns:
        df["OT Hours"] = pd.to_numeric(df["OT Hours"], errors="coerce")

    if "Agency Start Date" in df.columns:
        df["Agency Start Date"] = parse_agency_start_date(df["Agency Start Date"])

    return df.reset_index(drop=True)


def remove_negative_values(
    df: pd.DataFrame,
    columns: Iterable[str] = (
        "Base Salary",
        "Regular Gross Paid",
        "Total OT Paid",
        "Total Other Pay",
        "Regular Hours",
        "OT Hours",
    ),
) -> pd.DataFrame:
    """Drop rows whose numeric columns contain negative values.

    Negative values in payroll fields typically represent adjustments /
    refunds and are out-of-scope for the prediction task.

    Parameters
    ----------
    df:
        Cleaned DataFrame.
    columns:
        Column names that must be non-negative.

    Returns
    -------
    pandas.DataFrame
        Filtered DataFrame.
    """
    df = df.copy()
    before = len(df)
    mask = pd.Series(True, index=df.index)
    for col in columns:
        if col in df.columns:
            mask &= df[col].fillna(0) >= 0
    df = df.loc[mask].reset_index(drop=True)
    logger.info(
        "Removed %d rows with negative values (%.2f%%)",
        before - len(df),
        100.0 * (before - len(df)) / max(before, 1),
    )
    return df


def add_annualized_base_salary(df: pd.DataFrame) -> pd.DataFrame:
    """Derive a comparable annual salary across the four pay bases.

    - ``per Annum`` / ``Prorated Annual``: use ``Base Salary`` directly.
    - ``per Day``: multiply ``Base Salary`` by 250 working days.
    - ``per Hour``: multiply by 2080, except when ``Base Salary > 200`` — in
      that case treat the field as an already-annualized figure (mislabeled
      rows in the raw source).

    Parameters
    ----------
    df:
        DataFrame with ``Base Salary`` and ``Pay Basis`` columns.

    Returns
    -------
    pandas.DataFrame
        DataFrame with an additional ``Annualized_Base_Salary`` column.
    """
    df = df.copy()
    base = df["Base Salary"].astype(float)
    basis = df["Pay Basis"].astype(str).str.strip()

    annualized = base.copy()
    hourly = basis == "per Hour"
    daily = basis == "per Day"
    hourly_mislabeled = hourly & (base > 200)

    annualized.loc[hourly & ~hourly_mislabeled] = base.loc[hourly & ~hourly_mislabeled] * 2080.0
    annualized.loc[daily] = base.loc[daily] * 250.0
    # rows where hourly_mislabeled == True keep their raw base value

    df["Annualized_Base_Salary"] = annualized
    return df


def add_tenure_years(
    df: pd.DataFrame,
    snapshot_date: str = SNAPSHOT_DATE,
) -> pd.DataFrame:
    """Compute ``Tenure_Years`` as (snapshot - Agency Start Date) in years.

    Rows where the parsed date falls outside [1960-01-01, snapshot_date] are
    treated as invalid and dropped, matching the EDA notebook.

    Parameters
    ----------
    df:
        DataFrame with a parsed ``Agency Start Date`` column.
    snapshot_date:
        Date (ISO string) used as the tenure reference.

    Returns
    -------
    pandas.DataFrame
        Filtered DataFrame with ``Tenure_Years`` appended (float, years).
    """
    df = df.copy()
    before = len(df)
    snapshot = pd.Timestamp(snapshot_date)
    lower = pd.Timestamp("1960-01-01")

    dates = df["Agency Start Date"]
    valid = (dates >= lower) & (dates <= snapshot)
    df = df.loc[valid].reset_index(drop=True)
    logger.info("Dropped %d rows with invalid start dates", before - len(df))

    df["Tenure_Years"] = (snapshot - df["Agency Start Date"]).dt.days / 365.25
    return df


def add_log_and_flag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add log transforms for skewed money/hour columns and the hours flag.

    Uses ``np.log1p`` so zero values remain finite. Produces:
    ``Has_Regular_Hours``, ``Log_Annualized_Base_Salary``,
    ``Log_Regular_Gross_Paid``, ``Log_Total_Other_Pay`` and
    ``Log_Regular_Hours``.

    Parameters
    ----------
    df:
        DataFrame that already contains ``Annualized_Base_Salary``.

    Returns
    -------
    pandas.DataFrame
        DataFrame with the extra columns appended in-place.
    """
    df = df.copy()
    hours = df["Regular Hours"].fillna(0.0)
    df["Has_Regular_Hours"] = (hours > 0).astype(int)
    df["Log_Regular_Hours"] = np.log1p(hours.clip(lower=0))
    df["Log_Annualized_Base_Salary"] = np.log1p(df["Annualized_Base_Salary"].clip(lower=0))
    df["Log_Regular_Gross_Paid"] = np.log1p(df["Regular Gross Paid"].clip(lower=0))
    df["Log_Total_Other_Pay"] = np.log1p(df["Total Other Pay"].clip(lower=0))
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode Borough, Leave Status, and Pay Basis with fixed levels.

    Unknown levels are coalesced to 0; missing levels produce an all-zero
    column so the output always matches :data:`FEATURE_COLUMNS`.

    Parameters
    ----------
    df:
        Cleaned DataFrame with the three raw categorical columns.

    Returns
    -------
    pandas.DataFrame
        Original DataFrame plus one-hot columns.
    """
    df = df.copy()
    for col, levels in CATEGORICAL_LEVELS.items():
        values = df[col].astype(str).str.strip()
        for level in levels:
            df[f"{col}_{level}"] = (values == level).astype(int)
    return df


def _normalize_category_label(value: object) -> object:
    """Strip whitespace around ``/`` so ``Social / Community`` -> ``Social/Community``.

    The LLM-labeled CSV uses spaces around the slash; the canonical list in
    :data:`config.JOB_CATEGORIES` does not. Normalizing here lets the two
    formats round-trip without touching the raw data.
    """
    if not isinstance(value, str):
        return value
    return " / ".join(p.strip() for p in value.split("/")).replace(" / ", "/")


def encode_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Convert ``Category`` and ``Overtime_Risk`` strings to stable integers.

    Integer encodings follow the orderings in :data:`JOB_CATEGORIES` and
    :data:`OVERTIME_RISK_LEVELS`, so every model in the project shares the
    same label space.

    Parameters
    ----------
    df:
        DataFrame containing string target columns.

    Returns
    -------
    pandas.DataFrame
        DataFrame with ``Category_Encoded`` and ``Overtime_Risk_Encoded``
        appended.
    """
    df = df.copy()
    category_map = {label: idx for idx, label in enumerate(JOB_CATEGORIES)}
    overtime_map = {label: idx for idx, label in enumerate(OVERTIME_RISK_LEVELS)}

    df[TARGET_JOB_CATEGORY] = (
        df[RAW_CATEGORY_COL].map(_normalize_category_label).map(category_map)
    )
    df[TARGET_OVERTIME_RISK] = df[RAW_OVERTIME_COL].map(overtime_map)

    missing_cat = df[TARGET_JOB_CATEGORY].isna().sum()
    missing_ot = df[TARGET_OVERTIME_RISK].isna().sum()
    if missing_cat or missing_ot:
        logger.warning(
            "Target encoding produced NaNs: category=%d overtime=%d — dropping them",
            int(missing_cat),
            int(missing_ot),
        )
        df = df.dropna(subset=[TARGET_JOB_CATEGORY, TARGET_OVERTIME_RISK])

    df[TARGET_JOB_CATEGORY] = df[TARGET_JOB_CATEGORY].astype(int)
    df[TARGET_OVERTIME_RISK] = df[TARGET_OVERTIME_RISK].astype(int)
    return df


def add_agency_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Attach agency-level features: frequency, avg OT risk, avg category.

    These capture tendencies that generalize across employees in the same
    agency (e.g., NYPD tends to have high overtime).

    Parameters
    ----------
    df:
        DataFrame with ``Agency Name`` and the two encoded targets.

    Returns
    -------
    pandas.DataFrame
        DataFrame with :data:`AGGREGATE_FEATURES` appended.
    """
    df = df.copy()
    freq = df.groupby("Agency Name")["Agency Name"].transform("count")
    avg_ot = df.groupby("Agency Name")[TARGET_OVERTIME_RISK].transform("mean")
    avg_cat = df.groupby("Agency Name")[TARGET_JOB_CATEGORY].transform("mean")
    df["Agency_Frequency"] = freq.astype(float)
    df["Agency_AvgOT_Risk"] = avg_ot.astype(float)
    df["Agency_AvgCategory"] = avg_cat.astype(float)
    return df


def run_preprocessing(
    df: pd.DataFrame,
    snapshot_date: str = SNAPSHOT_DATE,
) -> pd.DataFrame:
    """End-to-end transformation from raw CSV rows to the 29-feature matrix.

    Parameters
    ----------
    df:
        Output of :func:`data_loader.load_raw_dataset` (or an equivalent
        raw DataFrame).
    snapshot_date:
        Reference date used to compute tenure.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing :data:`FEATURE_COLUMNS` + the two encoded target
        columns. Row order preserved.

    Example
    -------
    >>> raw = load_raw_dataset()
    >>> processed = run_preprocessing(raw)
    >>> processed.shape[1]
    31
    """
    steps = [
        ("clean_raw_dataframe", clean_raw_dataframe),
        ("remove_negative_values", remove_negative_values),
        ("add_annualized_base_salary", add_annualized_base_salary),
        (
            "add_tenure_years",
            lambda d: add_tenure_years(d, snapshot_date=snapshot_date),
        ),
        ("add_log_and_flag_features", add_log_and_flag_features),
        ("encode_categoricals", encode_categoricals),
        ("encode_targets", encode_targets),
        ("add_agency_aggregates", add_agency_aggregates),
    ]
    for name, step in steps:
        df = step(df)
        logger.info("After %s: %d rows x %d cols", name, len(df), df.shape[1])

    output_cols = FEATURE_COLUMNS + [TARGET_JOB_CATEGORY, TARGET_OVERTIME_RISK]
    missing = [c for c in output_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Preprocessing did not produce required columns: {missing}")
    return df[output_cols].reset_index(drop=True)


def compute_class_weights(y: np.ndarray, num_classes: Optional[int] = None) -> np.ndarray:
    """Inverse-frequency class weights normalized to have mean 1.

    Used by the deep-learning pipelines to feed ``CrossEntropyLoss`` when
    class imbalance is significant.

    Parameters
    ----------
    y:
        1-D integer array of labels.
    num_classes:
        Optional fixed class count. If ``None``, uses ``y.max() + 1``.

    Returns
    -------
    numpy.ndarray
        Weight vector of length ``num_classes``.
    """
    y = np.asarray(y).astype(int)
    if num_classes is None:
        num_classes = int(y.max()) + 1
    counts = np.bincount(y, minlength=num_classes).astype(float)
    # Avoid div-by-zero: classes absent from the training set get weight 1
    counts[counts == 0] = counts[counts > 0].mean() if (counts > 0).any() else 1.0
    weights = counts.sum() / (num_classes * counts)
    return weights.astype(np.float32)
