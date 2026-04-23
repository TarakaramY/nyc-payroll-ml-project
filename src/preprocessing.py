"""Data cleaning and feature engineering for the NYC Payroll pipeline.

Purpose:
    Port of ``Data_Preprocessing/data_preprocessing.ipynb``,
    ``EDA_Model_Strategy.ipynb`` (preprocessing steps only), and
    ``Data_processing_after_EDA.ipynb``. Running :func:`run_preprocessing` on
    the raw LLM-labelled CSV yields the exact 29-feature matrix persisted to
    ``data/full_processed.csv``, and :func:`generate_splits` produces the
    80/20 stratified train/test CSVs.

Pipeline overview (end-to-end):
    1. Drop spurious ``Unnamed: 0`` index from prior ``to_csv()``.
    2. Drop PII columns (``First Name``, ``Last Name``, ``Mid Init``).
    3. Drop leakage / redundant columns
       (``OT Hours``, ``Total OT Paid``, ``Title Description``,
        ``Payroll Number``) — see ARCHITECTURE.md for the rationale.
    4. Parse dollar-string financial columns to ``float``.
    5. Coerce ``Regular Hours`` to numeric; parse ``Agency Start Date``.
    6. Drop rows with any negative financial/hour value.
    7. Drop rows with missing targets or missing key categoricals.
    8. Median-fill remaining numeric NaNs.
    9. Flag hourly-mislabelled rows (``Pay Basis=='per Hour'`` and
       ``Base Salary > 200``) then compute ``Annualized_Base_Salary`` via
       the four-basis rule (per Annum / per Hour × 2080 / per Day × 260
       / Prorated Annual).
    10. Compute ``Tenure_Years`` vs the fixed snapshot date; replace
        impossible tenures with the median.
    11. Create ``Has_Regular_Hours`` binary flag.
    12. Drop ``Fiscal Year`` if it is constant (single-year slice only).
    13. ``log1p`` transform of ``Annualized_Base_Salary``,
        ``Regular Gross Paid``, ``Total Other Pay``, ``Regular Hours``.
    14. Rare-borough consolidation into ``"OTHER"`` (< 1% threshold), then
        one-hot encode ``Work Location Borough``, ``Leave Status as of
        June 30`` and ``Pay Basis`` (no drop-first).
    15. Agency encoding — ``Agency_Frequency`` (normalised), plus target-mean
        encodings ``Agency_AvgOT_Risk`` and ``Agency_AvgCategory``. Drop the
        raw ``Agency Name`` column.
    16. Label-encode ``Category`` and ordinally encode ``Overtime_Risk``.
    17. Drop now-redundant raw columns.
    18. ``StandardScaler`` on the continuous columns only (binary / one-hot /
        target columns are left unscaled).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import (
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
# Constants (match notebook CONFIG cell exactly)
# ---------------------------------------------------------------------------

HOURS_PER_YEAR: int = 2080   # 52 weeks × 40 hours
DAYS_PER_YEAR: int = 260     # 52 weeks × 5 working days
HOURLY_MISLABEL_THRESHOLD: float = 200.0
RARE_BOROUGH_THRESHOLD: float = 0.01  # levels under 1% become "OTHER"

PII_COLUMNS: Tuple[str, ...] = ("First Name", "Last Name", "Mid Init")

LEAKAGE_COLUMNS: Tuple[str, ...] = (
    "OT Hours",
    "Total OT Paid",
    "Title Description",
    "Payroll Number",
)

MONEY_COLUMNS: Tuple[str, ...] = (
    "Base Salary",
    "Regular Gross Paid",
    "Total Other Pay",
)

CATEGORICAL_NAN_DROP_COLUMNS: Tuple[str, ...] = (
    "Work Location Borough",
    "Leave Status as of June 30",
    "Agency Name",
    "Pay Basis",
    "Agency Start Date",
)

ONE_HOT_COLUMNS: Tuple[str, ...] = (
    "Work Location Borough",
    "Leave Status as of June 30",
    "Pay Basis",
)

LOG_TRANSFORM_SOURCE_COLUMNS: Tuple[str, ...] = (
    "Annualized_Base_Salary",
    "Regular Gross Paid",
    "Total Other Pay",
    "Regular Hours",
)


# ---------------------------------------------------------------------------
# Container for fitted state
# ---------------------------------------------------------------------------

@dataclass
class PreprocessingArtifacts:
    """State captured by :func:`run_preprocessing` for inspection / reuse.

    Populated only if the caller passes an instance in; contains the median
    fills, rare-borough list, agency lookup maps, and scaler parameters
    needed to transform new data consistently.
    """

    median_tenure: Optional[float] = None
    median_numeric: Dict[str, float] = field(default_factory=dict)
    rare_boroughs: List[str] = field(default_factory=list)
    agency_freq_map: Dict[str, float] = field(default_factory=dict)
    agency_ot_map: Dict[str, float] = field(default_factory=dict)
    agency_cat_map: Dict[str, float] = field(default_factory=dict)
    category_classes: List[str] = field(default_factory=list)
    continuous_columns: List[str] = field(default_factory=list)
    scaler_means: Dict[str, float] = field(default_factory=dict)
    scaler_scales: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Column-level parsers
# ---------------------------------------------------------------------------

def parse_money_column(series: pd.Series) -> pd.Series:
    """Parse a currency-formatted string column into ``float``.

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
    return pd.to_numeric(
        series.astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False),
        errors="coerce",
    )


def _normalize_category_label(value: object) -> object:
    """Strip whitespace around ``/`` in a raw ``Category`` string.

    The LLM-labelled CSV uses ``"Social / Community Services"``; the canonical
    list in :data:`config.JOB_CATEGORIES` uses ``"Social/Community Services"``.
    """
    if not isinstance(value, str):
        return value
    parts = [p.strip() for p in value.split("/")]
    return "/".join(parts)


# ---------------------------------------------------------------------------
# Cleaning / engineering pieces (each mirrors one cell of the notebook)
# ---------------------------------------------------------------------------

def drop_spurious_index(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the ``Unnamed: 0`` column if a prior ``to_csv()`` kept the index."""
    if "Unnamed: 0" in df.columns:
        return df.drop(columns=["Unnamed: 0"])
    return df


def drop_pii(df: pd.DataFrame) -> pd.DataFrame:
    """Drop PII columns that cannot generalise and may introduce bias."""
    cols = [c for c in PII_COLUMNS if c in df.columns]
    return df.drop(columns=cols) if cols else df


def drop_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that leak the target or trivially solve the task.

    Rationale (from ``Data_processing_after_EDA.ipynb``):

    - ``OT Hours`` directly determines ``Overtime_Risk`` (target leakage).
    - ``Total OT Paid`` is 0.79-correlated with OT Hours (near-duplicate).
    - ``Title Description`` was the input to the LLM that produced
      ``Category`` — keeping it reduces Task 1 to a 1:1 lookup.
    - ``Payroll Number`` is an administrative tracking code, not a feature.
    """
    cols = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    return df.drop(columns=cols) if cols else df


def parse_money_and_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce financial columns to ``float`` and parse the agency start date."""
    df = df.copy()
    for col in MONEY_COLUMNS:
        if col in df.columns:
            df[col] = parse_money_column(df[col])
    if "Regular Hours" in df.columns:
        df["Regular Hours"] = pd.to_numeric(df["Regular Hours"], errors="coerce")
    if "Agency Start Date" in df.columns:
        df["Agency Start Date"] = pd.to_datetime(df["Agency Start Date"], errors="coerce")
    return df


def drop_negative_value_rows(
    df: pd.DataFrame,
    columns: Iterable[str] = (
        "Base Salary",
        "Regular Hours",
        "Regular Gross Paid",
        "Total Other Pay",
    ),
) -> pd.DataFrame:
    """Drop rows with a negative value in any financial / hour column.

    Negative values represent payroll adjustments / refunds and are
    out-of-scope for the prediction task.
    """
    before = len(df)
    neg_mask = pd.Series(False, index=df.index)
    for col in columns:
        if col in df.columns:
            neg_mask |= df[col].fillna(0) < 0
    df = df.loc[~neg_mask].reset_index(drop=True)
    logger.info(
        "Removed %d rows with negative values (%.3f%%)",
        before - len(df),
        100 * (before - len(df)) / max(before, 1),
    )
    return df


def drop_rows_with_missing_targets_or_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing targets or missing key categorical fields."""
    df = df.copy()
    before = len(df)
    df = df.dropna(subset=[RAW_CATEGORY_COL, RAW_OVERTIME_COL])
    logger.info("Dropped %d rows with missing target labels", before - len(df))

    cat_cols = [c for c in CATEGORICAL_NAN_DROP_COLUMNS if c in df.columns]
    before = len(df)
    df = df.dropna(subset=cat_cols)
    logger.info("Dropped %d rows with missing key categoricals", before - len(df))
    return df.reset_index(drop=True)


def median_fill_numeric(
    df: pd.DataFrame,
    columns: Iterable[str] = ("Base Salary", "Regular Hours", "Regular Gross Paid", "Total Other Pay"),
    artifacts: Optional[PreprocessingArtifacts] = None,
) -> pd.DataFrame:
    """Fill numeric NaNs with the per-column median (captured into artifacts)."""
    df = df.copy()
    for col in columns:
        if col in df.columns and df[col].isna().any():
            median_val = float(df[col].median())
            df[col] = df[col].fillna(median_val)
            if artifacts is not None:
                artifacts.median_numeric[col] = median_val
    return df


def add_annualized_base_salary(df: pd.DataFrame) -> pd.DataFrame:
    """Derive a comparable annual salary across the four pay bases.

    - ``per Annum`` / ``Prorated Annual``: keep ``Base Salary``.
    - ``per Day``: multiply by :data:`DAYS_PER_YEAR` (260 working days).
    - ``per Hour``: multiply by :data:`HOURS_PER_YEAR` (2080), except when
      ``Base Salary > 200`` — those rows are mislabelled annual figures and
      stay as-is.
    """
    df = df.copy()
    base = df["Base Salary"].astype(float)
    basis = df["Pay Basis"].astype(str).str.strip()
    annualized = base.copy()

    hourly = basis == "per Hour"
    daily = basis == "per Day"
    mislabel = hourly & (base > HOURLY_MISLABEL_THRESHOLD)

    annualized.loc[hourly & ~mislabel] = base.loc[hourly & ~mislabel] * HOURS_PER_YEAR
    annualized.loc[daily] = base.loc[daily] * DAYS_PER_YEAR

    df["Annualized_Base_Salary"] = annualized
    if int(mislabel.sum()):
        logger.info("Treated %d hourly-mislabelled rows as already annual", int(mislabel.sum()))
    return df


def add_tenure_years(
    df: pd.DataFrame,
    snapshot_date: str = SNAPSHOT_DATE,
    artifacts: Optional[PreprocessingArtifacts] = None,
) -> pd.DataFrame:
    """Compute ``Tenure_Years`` as ``(snapshot - Agency Start Date)`` in years.

    Rows with negative, > 65-year, or NaN tenure are filled with the median
    of the valid rows — matching the notebook's behaviour.
    """
    df = df.copy()
    snapshot = pd.Timestamp(snapshot_date)
    tenure = (snapshot - df["Agency Start Date"]).dt.days / 365.25

    invalid = (tenure < 0) | (tenure > 65) | tenure.isna()
    median_tenure = float(tenure.loc[~invalid].median()) if (~invalid).any() else 0.0
    tenure.loc[invalid] = median_tenure

    df["Tenure_Years"] = tenure
    if artifacts is not None:
        artifacts.median_tenure = median_tenure
    if int(invalid.sum()):
        logger.info(
            "Filled %d invalid tenure values with median %.1f yrs",
            int(invalid.sum()),
            median_tenure,
        )
    return df


def add_has_regular_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Create the binary ``Has_Regular_Hours`` indicator (salaried vs hourly)."""
    df = df.copy()
    df["Has_Regular_Hours"] = (df["Regular Hours"].fillna(0) > 0).astype(int)
    return df


def drop_constant_fiscal_year(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ``Fiscal Year`` if the slice only contains a single year."""
    if "Fiscal Year" in df.columns and df["Fiscal Year"].nunique() <= 1:
        logger.info("Dropping constant Fiscal Year column")
        return df.drop(columns=["Fiscal Year"])
    return df


def add_log_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``Log_<col>`` features via ``log1p(x.clip(0))`` to tame right skew."""
    df = df.copy()
    for col in LOG_TRANSFORM_SOURCE_COLUMNS:
        if col in df.columns:
            df[f"Log_{col.replace(' ', '_')}"] = np.log1p(df[col].clip(lower=0))
    return df


def consolidate_rare_boroughs(
    df: pd.DataFrame,
    threshold: float = RARE_BOROUGH_THRESHOLD,
    artifacts: Optional[PreprocessingArtifacts] = None,
) -> pd.DataFrame:
    """Collapse borough levels appearing in <``threshold`` fraction into ``"OTHER"``."""
    df = df.copy()
    col = "Work Location Borough"
    if col not in df.columns:
        return df
    share = df[col].value_counts(normalize=True)
    rare = share[share < threshold].index.tolist()
    if rare:
        df[col] = df[col].replace(rare, "OTHER")
        logger.info("Grouped %d rare boroughs into 'OTHER': %s", len(rare), rare)
    if artifacts is not None:
        artifacts.rare_boroughs = list(rare)
    return df


def one_hot_encode(df: pd.DataFrame, columns: Iterable[str] = ONE_HOT_COLUMNS) -> pd.DataFrame:
    """One-hot encode the categorical columns (``pd.get_dummies``, no drop)."""
    cols = [c for c in columns if c in df.columns]
    return pd.get_dummies(df, columns=cols, drop_first=False, dtype=int)


def add_agency_encodings(
    df: pd.DataFrame,
    artifacts: Optional[PreprocessingArtifacts] = None,
) -> pd.DataFrame:
    """Replace high-cardinality ``Agency Name`` with three numeric summaries.

    - ``Agency_Frequency`` — share of rows per agency (``value_counts(normalize=True)``).
    - ``Agency_AvgOT_Risk`` — mean of the ordinal overtime-risk encoding (0–3).
    - ``Agency_AvgCategory`` — mean of the label-encoded job category.

    The raw ``Agency Name`` column is dropped.
    """
    df = df.copy()

    freq_map = df["Agency Name"].value_counts(normalize=True).to_dict()
    df["Agency_Frequency"] = df["Agency Name"].map(freq_map).astype(float)

    ot_map = {"No Overtime": 0, "Low": 1, "Medium": 2, "High": 3}
    df["_ot_numeric"] = df[RAW_OVERTIME_COL].map(ot_map)
    agency_ot_map = df.groupby("Agency Name")["_ot_numeric"].mean().to_dict()
    df["Agency_AvgOT_Risk"] = df["Agency Name"].map(agency_ot_map).astype(float)

    le_cat = LabelEncoder()
    df["_cat_numeric"] = le_cat.fit_transform(df[RAW_CATEGORY_COL])
    agency_cat_map = df.groupby("Agency Name")["_cat_numeric"].mean().to_dict()
    df["Agency_AvgCategory"] = df["Agency Name"].map(agency_cat_map).astype(float)

    df = df.drop(columns=["Agency Name", "_ot_numeric", "_cat_numeric"])

    if artifacts is not None:
        artifacts.agency_freq_map = {k: float(v) for k, v in freq_map.items()}
        artifacts.agency_ot_map = {k: float(v) for k, v in agency_ot_map.items()}
        artifacts.agency_cat_map = {k: float(v) for k, v in agency_cat_map.items()}
        artifacts.category_classes = list(le_cat.classes_)
    return df


def encode_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the string targets to canonical integer encodings.

    ``Category`` → int in [0, 9] via :data:`JOB_CATEGORIES` ordering.
    ``Overtime_Risk`` → int in [0, 3] via :data:`OVERTIME_RISK_LEVELS` ordering.
    Raw string columns are dropped.
    """
    df = df.copy()
    cat_map = {label: idx for idx, label in enumerate(JOB_CATEGORIES)}
    ot_map = {label: idx for idx, label in enumerate(OVERTIME_RISK_LEVELS)}

    df[TARGET_JOB_CATEGORY] = (
        df[RAW_CATEGORY_COL].map(_normalize_category_label).map(cat_map)
    )
    df[TARGET_OVERTIME_RISK] = df[RAW_OVERTIME_COL].map(ot_map)

    missing = df[[TARGET_JOB_CATEGORY, TARGET_OVERTIME_RISK]].isna().sum().sum()
    if missing:
        logger.warning("Dropping %d rows with un-mappable target labels", int(missing))
        df = df.dropna(subset=[TARGET_JOB_CATEGORY, TARGET_OVERTIME_RISK])

    df[TARGET_JOB_CATEGORY] = df[TARGET_JOB_CATEGORY].astype(int)
    df[TARGET_OVERTIME_RISK] = df[TARGET_OVERTIME_RISK].astype(int)

    return df.drop(columns=[RAW_CATEGORY_COL, RAW_OVERTIME_COL])


def drop_redundant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop raw columns replaced by engineered features."""
    for col in ("Agency Start Date", "Base Salary"):
        if col in df.columns:
            df = df.drop(columns=[col])
    return df


def scale_continuous(
    df: pd.DataFrame,
    artifacts: Optional[PreprocessingArtifacts] = None,
) -> pd.DataFrame:
    """Apply ``StandardScaler`` to continuous (non-binary, non-target) columns.

    Binary / one-hot columns (``nunique() <= 2``) are left unscaled so their
    0/1 meaning is preserved; the encoded target columns are left alone too.
    """
    df = df.copy()
    targets = {TARGET_JOB_CATEGORY, TARGET_OVERTIME_RISK}
    binary = {c for c in df.columns if df[c].nunique() <= 2}

    continuous = [
        c
        for c in df.columns
        if c not in targets
        and c not in binary
        and df[c].dtype.kind in "fi"
    ]
    if not continuous:
        return df

    scaler = StandardScaler()
    df[continuous] = scaler.fit_transform(df[continuous])
    if artifacts is not None:
        artifacts.continuous_columns = list(continuous)
        artifacts.scaler_means = dict(zip(continuous, map(float, scaler.mean_)))
        artifacts.scaler_scales = dict(zip(continuous, map(float, scaler.scale_)))
    logger.info("StandardScaler fit on %d continuous columns", len(continuous))
    return df


# ---------------------------------------------------------------------------
# End-to-end runners
# ---------------------------------------------------------------------------

def run_preprocessing(
    df: pd.DataFrame,
    snapshot_date: str = SNAPSHOT_DATE,
    artifacts: Optional[PreprocessingArtifacts] = None,
) -> pd.DataFrame:
    """Transform a raw / LLM-labelled DataFrame into the 29-feature matrix.

    Parameters
    ----------
    df:
        Output of :func:`data_loader.load_raw_dataset` (or equivalent).
    snapshot_date:
        Reference date used to compute tenure.
    artifacts:
        Optional container to collect fitted state (median fills, scaler
        params, rare-borough list, etc.).

    Returns
    -------
    pandas.DataFrame
        DataFrame containing :data:`FEATURE_COLUMNS` + the two encoded
        target columns.

    Example
    -------
    >>> raw = load_raw_dataset()
    >>> processed = run_preprocessing(raw)
    >>> processed.shape[1]
    31
    """
    if artifacts is None:
        artifacts = PreprocessingArtifacts()

    steps = [
        ("drop_spurious_index", drop_spurious_index),
        ("drop_pii", drop_pii),
        ("drop_leakage", drop_leakage),
        ("parse_money_and_dates", parse_money_and_dates),
        ("drop_negative_value_rows", drop_negative_value_rows),
        ("drop_rows_with_missing_targets_or_categoricals",
         drop_rows_with_missing_targets_or_categoricals),
        ("median_fill_numeric", lambda d: median_fill_numeric(d, artifacts=artifacts)),
        ("add_annualized_base_salary", add_annualized_base_salary),
        ("add_tenure_years",
         lambda d: add_tenure_years(d, snapshot_date=snapshot_date, artifacts=artifacts)),
        ("add_has_regular_hours", add_has_regular_hours),
        ("drop_constant_fiscal_year", drop_constant_fiscal_year),
        ("add_log_transforms", add_log_transforms),
        ("consolidate_rare_boroughs",
         lambda d: consolidate_rare_boroughs(d, artifacts=artifacts)),
        ("one_hot_encode", one_hot_encode),
        ("add_agency_encodings",
         lambda d: add_agency_encodings(d, artifacts=artifacts)),
        ("encode_targets", encode_targets),
        ("drop_redundant_columns", drop_redundant_columns),
        ("scale_continuous", lambda d: scale_continuous(d, artifacts=artifacts)),
    ]
    for name, step in steps:
        df = step(df)
        logger.info("After %-48s : %d rows × %d cols", name, len(df), df.shape[1])

    _validate_feature_columns(df)
    return df.reset_index(drop=True)


def _validate_feature_columns(df: pd.DataFrame) -> None:
    """Raise if the output schema drifts from :data:`FEATURE_COLUMNS`."""
    expected = set(FEATURE_COLUMNS) | {TARGET_JOB_CATEGORY, TARGET_OVERTIME_RISK}
    missing = expected - set(df.columns)
    if missing:
        raise RuntimeError(
            "run_preprocessing did not produce required columns: "
            f"{sorted(missing)}"
        )


def generate_splits(
    processed: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return stratified 80/20 train/test DataFrames — stratified on Category.

    Parameters
    ----------
    processed:
        Fully processed DataFrame returned by :func:`run_preprocessing`.
    test_size, random_state:
        Forwarded to ``sklearn.model_selection.train_test_split``.

    Returns
    -------
    (train_df, test_df):
        Two DataFrames summing to the input row count.
    """
    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        processed,
        test_size=test_size,
        random_state=random_state,
        stratify=processed[TARGET_JOB_CATEGORY],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Standalone initial cleaning (mirrors data_preprocessing.ipynb)
# ---------------------------------------------------------------------------

def apply_llm_title_labels(
    df: pd.DataFrame,
    judged_titles: pd.DataFrame,
    title_col: str = "Job_Title",
    label_col: str = "Judge_Category",
) -> pd.DataFrame:
    """Merge an LLM-labelled title lookup to create the ``Category`` column.

    Mirrors Cell 2 of ``Data_Preprocessing/data_preprocessing.ipynb``.

    Parameters
    ----------
    df:
        Raw payroll DataFrame with ``Title Description`` present.
    judged_titles:
        DataFrame with the LLM-derived mapping (columns ``Job_Title`` and
        ``Judge_Category`` by default).
    title_col, label_col:
        Column names inside ``judged_titles``.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with a new ``Category`` column; unmapped rows are
        labelled ``"Other"``.
    """
    df = df.copy()
    mapping = dict(zip(judged_titles[title_col], judged_titles[label_col]))
    df[RAW_CATEGORY_COL] = df["Title Description"].map(mapping).fillna("Other")
    return df


def derive_overtime_risk(
    df: pd.DataFrame,
    ot_hours_col: str = "OT Hours",
    out_col: str = RAW_OVERTIME_COL,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Bin ``OT Hours`` into the 4 ordinal risk levels using non-zero tertiles.

    Mirrors Cell 5 of ``Data_Preprocessing/data_preprocessing.ipynb``.

    Parameters
    ----------
    df:
        DataFrame with the raw ``OT Hours`` column.
    ot_hours_col, out_col:
        Input / output column names.

    Returns
    -------
    (df, cutoffs):
        DataFrame with the new ``Overtime_Risk`` string column and a dict
        containing the ``p33`` and ``p66`` cutoffs (computed over non-zero
        rows).
    """
    df = df.copy()
    df[ot_hours_col] = pd.to_numeric(df[ot_hours_col], errors="coerce").fillna(0)
    non_zero = df.loc[df[ot_hours_col] > 0, ot_hours_col]
    p33 = float(non_zero.quantile(0.33)) if len(non_zero) else 0.0
    p66 = float(non_zero.quantile(0.66)) if len(non_zero) else 0.0

    def _bin(hours: float) -> str:
        if hours == 0:
            return "No Overtime"
        if hours <= p33:
            return "Low"
        if hours <= p66:
            return "Medium"
        return "High"

    df[out_col] = df[ot_hours_col].apply(_bin)
    return df, {"p33": p33, "p66": p66}


def initial_clean_from_raw(
    df: pd.DataFrame,
    judged_titles: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Produce the ``Dataset_Removing_NA.csv`` equivalent from a raw CSV.

    Mirrors ``Data_Preprocessing/data_preprocessing.ipynb`` end-to-end:

    1. Drop rows missing ``Title Description`` / ``Work Location Borough``.
    2. Attach the LLM-derived ``Category`` column via ``judged_titles``
       (if provided).
    3. Derive ``Overtime_Risk`` from ``OT Hours`` tertiles (if not already
       present).

    Parameters
    ----------
    df:
        Raw NYC payroll CSV (the unlabelled source).
    judged_titles:
        Optional LLM-mapping DataFrame with columns ``Job_Title`` +
        ``Judge_Category``. If omitted and ``df`` already has a ``Category``
        column, that column is kept untouched.

    Returns
    -------
    pandas.DataFrame
        Ready to be written as ``Dataset_Removing_NA.csv`` or fed into
        :func:`run_preprocessing`.
    """
    df = df.copy()
    before = len(df)
    df = df.dropna(subset=["Title Description", "Work Location Borough"]).reset_index(drop=True)
    logger.info("Dropped %d rows missing title/borough", before - len(df))

    if judged_titles is not None:
        df = apply_llm_title_labels(df, judged_titles)
    elif RAW_CATEGORY_COL not in df.columns:
        raise ValueError(
            "Raw CSV has no 'Category' column and no judged_titles lookup was "
            "provided. Supply the LLM mapping or start from a CSV that already "
            "contains the Category column."
        )

    if RAW_OVERTIME_COL not in df.columns:
        df, cutoffs = derive_overtime_risk(df)
        logger.info("Derived Overtime_Risk with cutoffs %s", cutoffs)

    return df


def compute_class_weights(y: np.ndarray, num_classes: Optional[int] = None) -> np.ndarray:
    """Inverse-frequency class weights normalised to have mean 1.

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
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return weights.astype(np.float32)
