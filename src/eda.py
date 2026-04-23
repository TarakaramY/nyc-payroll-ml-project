"""Exploratory data analysis module.

Purpose:
    Port of the 13 EDA analyses from
    ``Data_Preprocessing/EDA_Model_Strategy.ipynb`` (plus the smaller set in
    ``data_preprocessing.ipynb``). Every function is self-contained, takes a
    DataFrame as input, and writes plots / CSV summaries into a given output
    directory. A top-level :func:`run_full_eda` orchestrates the lot.

Usage
-----

Programmatic::

    from src.data_loader import load_raw_dataset
    from src.eda import run_full_eda

    df = load_raw_dataset()
    report = run_full_eda(df)       # writes PNGs/CSVs to artifacts/plots/eda/
    print(report.summary_csv)

CLI (from the repo root)::

    python -m src.main eda

Design notes
------------
- These helpers expect the *raw* DataFrame (after the lightweight cleaning
  in ``data_preprocessing.ipynb`` — i.e. NaN drops on title/borough, plus
  the LLM-labelled ``Category`` column). The EDA is intentionally done on
  the minimally-processed dataset so the plots remain interpretable.
- Matplotlib uses the ``Agg`` backend so plots save without a display.
- Summary tables are also written as CSVs next to the PNGs so you can link
  them from reports without re-running the notebook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from .config import PATHS
from .preprocessing import parse_money_column
from .utils import ensure_directories, get_logger

logger = get_logger(__name__)

# Style settings mirror the notebook
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 110

OVERTIME_ORDER: List[str] = ["No Overtime", "Low", "Medium", "High"]
OVERTIME_COLORS: List[str] = ["#d9d9d9", "#74c476", "#fd8d3c", "#e31a1c"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _default_output_dir() -> Path:
    """Return the default EDA output directory under ``artifacts/plots/eda/``."""
    ensure_directories()
    out = PATHS.plots_dir / "eda"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _save(fig: plt.Figure, path: Path) -> Path:
    """Tight-layout + savefig + close, returning the written path."""
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _prepare_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the minimal cleaning steps the EDA notebook assumes.

    - Drop spurious ``Unnamed: 0``.
    - Parse the 4 dollar-string columns to float.
    - Coerce ``Regular Hours`` and ``OT Hours`` to numeric.
    - Parse ``Agency Start Date``.
    """
    df = df.copy()
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    for col in ("Base Salary", "Regular Gross Paid", "Total OT Paid", "Total Other Pay"):
        if col in df.columns:
            df[col] = parse_money_column(df[col])
    for col in ("Regular Hours", "OT Hours"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Agency Start Date" in df.columns:
        df["Agency Start Date"] = pd.to_datetime(df["Agency Start Date"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# 1. Schema & missing-value analysis
# ---------------------------------------------------------------------------

def schema_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a column-level schema summary (dtype, nulls, unique, sample).

    Mirrors the "Schema inspection" cell of ``EDA_Model_Strategy.ipynb``.
    """
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null": df.notnull().sum(),
            "null": df.isnull().sum(),
            "null_%": (df.isnull().sum() / len(df) * 100).round(3),
            "n_unique": df.nunique(),
            "sample_val": df.iloc[0] if len(df) else None,
        }
    )


def missing_value_report(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Dict[str, Path]:
    """Plot missing-value rates per column and write a CSV summary.

    Parameters
    ----------
    df:
        Input DataFrame.
    output_dir:
        Directory for outputs. Defaults to ``artifacts/plots/eda/``.

    Returns
    -------
    dict
        ``{"plot": PNG path, "csv": CSV path}``.
    """
    output_dir = output_dir or _default_output_dir()
    miss = df.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    miss_pct = (miss / len(df) * 100).round(3)

    summary = pd.DataFrame({"missing_count": miss, "missing_%": miss_pct})
    csv_path = output_dir / "missing_values.csv"
    summary.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(miss))))
    miss_pct.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Missing %")
    ax.set_title("Missing Value Rate by Column")
    for p in ax.patches:
        ax.annotate(
            f"{p.get_width():.2f}%",
            (p.get_width() + 0.3, p.get_y() + 0.3),
            fontsize=9,
        )
    return {"plot": _save(fig, output_dir / "missing_values.png"), "csv": csv_path}


# ---------------------------------------------------------------------------
# 2. Duplicates + negative-value audits
# ---------------------------------------------------------------------------

def duplicate_report(df: pd.DataFrame) -> Dict[str, int]:
    """Return the number of fully duplicated rows."""
    n = int(df.duplicated().sum())
    return {"duplicates": n, "rows": len(df)}


def negative_value_report(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Count negative values in the 6 numeric payroll columns; write CSV."""
    output_dir = output_dir or _default_output_dir()
    columns = [
        "Base Salary",
        "Regular Hours",
        "Regular Gross Paid",
        "OT Hours",
        "Total OT Paid",
        "Total Other Pay",
    ]
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        n_neg = int((df[col] < 0).sum())
        rows.append({"column": col, "n_negative": n_neg, "pct": n_neg / len(df) * 100})
    summary = pd.DataFrame(rows)
    csv_path = output_dir / "negative_value_audit.csv"
    summary.to_csv(csv_path, index=False)
    return csv_path


# ---------------------------------------------------------------------------
# 3. Outlier detection via IQR
# ---------------------------------------------------------------------------

def _iqr_outlier_count(series: pd.Series) -> int:
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())


def outlier_report(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Dict[str, Path]:
    """IQR-based outlier counts + grid of boxplots for the 6 payroll columns."""
    output_dir = output_dir or _default_output_dir()
    columns = [
        "Base Salary",
        "Regular Hours",
        "Regular Gross Paid",
        "OT Hours",
        "Total OT Paid",
        "Total Other Pay",
    ]
    columns = [c for c in columns if c in df.columns]

    summary = pd.DataFrame(
        {"outlier_count": {c: _iqr_outlier_count(df[c].dropna()) for c in columns}}
    )
    summary["outlier_%"] = (summary["outlier_count"] / len(df) * 100).round(2)
    csv_path = output_dir / "outlier_report.csv"
    summary.to_csv(csv_path)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for i, col in enumerate(columns):
        ax = axes.flatten()[i]
        ax.boxplot(
            df[col].dropna(),
            vert=False,
            flierprops=dict(marker=".", alpha=0.2),
        )
        ax.set_title(col)
        ax.set_xlabel("Value")
    fig.suptitle("Outlier Detection via Boxplots", fontsize=14, y=1.01)
    return {"plot": _save(fig, output_dir / "outlier_boxplots.png"), "csv": csv_path}


# ---------------------------------------------------------------------------
# 4. Class imbalance
# ---------------------------------------------------------------------------

def class_imbalance_report(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Dict[str, object]:
    """Dual bar chart — Category (horizontal) and Overtime_Risk (vertical)."""
    output_dir = output_dir or _default_output_dir()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    cat_counts = df["Category"].value_counts()
    cat_counts.plot(
        kind="barh",
        ax=axes[0],
        color=sns.color_palette("Blues_r", len(cat_counts)),
    )
    axes[0].set_title("Task 1: Job Category Distribution", fontsize=13)
    axes[0].set_xlabel("Count")
    for p in axes[0].patches:
        axes[0].annotate(
            f"{int(p.get_width()):,}",
            (p.get_width() + 500, p.get_y() + 0.25),
            fontsize=8,
        )

    ot_counts = df["Overtime_Risk"].value_counts().reindex(OVERTIME_ORDER)
    ot_counts.plot(
        kind="bar",
        ax=axes[1],
        color=OVERTIME_COLORS,
        edgecolor="white",
        rot=0,
    )
    axes[1].set_title("Task 2: Overtime Risk Distribution", fontsize=13)
    axes[1].set_ylabel("Count")
    for p in axes[1].patches:
        axes[1].annotate(
            f"{int(p.get_height()):,}",
            (p.get_x() + 0.1, p.get_height() + 2000),
            fontsize=10,
        )

    plot_path = _save(fig, output_dir / "class_imbalance.png")

    ratio_cat = round(cat_counts.max() / cat_counts.min(), 1)
    ratio_ot = round(ot_counts["No Overtime"] / ot_counts["High"], 1)

    summary = pd.DataFrame(
        {
            "task": ["Category max/min", "Overtime_Risk (No OT / High)"],
            "ratio": [ratio_cat, ratio_ot],
        }
    )
    csv_path = output_dir / "class_imbalance.csv"
    summary.to_csv(csv_path, index=False)
    return {"plot": plot_path, "csv": csv_path, "ratios": summary}


# ---------------------------------------------------------------------------
# 5. Raw vs log-transformed numeric distributions
# ---------------------------------------------------------------------------

def plot_numeric_distributions(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """2-row grid — raw histograms (top) vs log1p-transformed (bottom)."""
    output_dir = output_dir or _default_output_dir()
    skew_cols = ["Base Salary", "Regular Gross Paid", "Total OT Paid", "Total Other Pay"]
    skew_cols = [c for c in skew_cols if c in df.columns]

    fig, axes = plt.subplots(2, len(skew_cols), figsize=(4.5 * len(skew_cols), 8))
    for i, col in enumerate(skew_cols):
        data = df[col].dropna()
        axes[0, i].hist(data, bins=80, color="steelblue", alpha=0.7, edgecolor="none")
        axes[0, i].set_title(f"{col}\n(raw, skew={data.skew():.1f})", fontsize=9)
        log_data = np.log1p(np.clip(data, 0, None))
        axes[1, i].hist(log_data, bins=80, color="darkorange", alpha=0.7, edgecolor="none")
        axes[1, i].set_title(f"log1p({col})\n(skew={log_data.skew():.2f})", fontsize=9)
    axes[0, 0].set_ylabel("Frequency (raw)")
    axes[1, 0].set_ylabel("Frequency (log1p)")
    fig.suptitle("Raw vs Log-Transformed Financial Features", fontsize=13, y=1.01)
    return _save(fig, output_dir / "numeric_distributions_raw_vs_log.png")


def plot_regular_hours_distribution(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Histogram of ``Regular Hours`` — highlights the 88% zero-inflation."""
    output_dir = output_dir or _default_output_dir()
    fig, ax = plt.subplots(figsize=(10, 4))
    df["Regular Hours"].dropna().hist(bins=60, ax=ax, color="teal", alpha=0.75)
    ax.set_title("Distribution of Regular Hours")
    ax.set_xlabel("Regular Hours")
    ax.set_ylabel("Count")
    return _save(fig, output_dir / "regular_hours_distribution.png")


# ---------------------------------------------------------------------------
# 6. Pay Basis analysis
# ---------------------------------------------------------------------------

def pay_basis_report(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Dict[str, Path]:
    """Bar chart of Pay Basis + salary summary per basis."""
    output_dir = output_dir or _default_output_dir()
    fig, ax = plt.subplots(figsize=(8, 4))
    pay_counts = df["Pay Basis"].value_counts()
    pay_counts.plot(
        kind="bar",
        ax=ax,
        color=sns.color_palette("Set2", len(pay_counts)),
        rot=20,
    )
    ax.set_title("Pay Basis Distribution")
    ax.set_ylabel("Count")
    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height()):,}",
            (p.get_x() + 0.05, p.get_height() + 3000),
            fontsize=9,
        )
    plot_path = _save(fig, output_dir / "pay_basis_distribution.png")

    summary = (
        df.groupby("Pay Basis")["Base Salary"]
        .agg(["mean", "median", "count"])
        .round(2)
    )
    csv_path = output_dir / "pay_basis_summary.csv"
    summary.to_csv(csv_path)
    return {"plot": plot_path, "csv": csv_path}


# ---------------------------------------------------------------------------
# 7. Work Location Borough
# ---------------------------------------------------------------------------

def borough_report(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Side-by-side bar charts — borough count and mean OT paid per borough."""
    output_dir = output_dir or _default_output_dir()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    borough_counts = df["Work Location Borough"].value_counts()
    borough_counts.plot(
        kind="bar",
        ax=axes[0],
        color=sns.color_palette("tab10"),
        rot=30,
    )
    axes[0].set_title("Work Location Borough — Count")
    axes[0].set_ylabel("Count")

    if "Total OT Paid" in df.columns:
        df.groupby("Work Location Borough")["Total OT Paid"].mean().sort_values(
            ascending=False
        ).plot(kind="bar", ax=axes[1], color="tomato", rot=30)
        axes[1].set_title("Mean OT Paid by Borough")
        axes[1].set_ylabel("Mean Total OT Paid ($)")
        axes[1].yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"${x:,.0f}")
        )
    return _save(fig, output_dir / "borough_report.png")


# ---------------------------------------------------------------------------
# 8. Top agencies by count and OT spend
# ---------------------------------------------------------------------------

def top_agencies_report(
    df: pd.DataFrame, top_k: int = 15, output_dir: Optional[Path] = None
) -> Path:
    """Top ``top_k`` agencies by employee count and by Total OT Paid."""
    output_dir = output_dir or _default_output_dir()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    top_agencies = df["Agency Name"].value_counts().head(top_k)
    top_agencies.plot(kind="barh", ax=axes[0], color="steelblue", alpha=0.8)
    axes[0].set_title(f"Top {top_k} Agencies by Employee Count")
    axes[0].set_xlabel("Count")
    axes[0].invert_yaxis()

    if "Total OT Paid" in df.columns:
        top_ot = df.groupby("Agency Name")["Total OT Paid"].sum().nlargest(top_k)
        top_ot.plot(kind="barh", ax=axes[1], color="tomato", alpha=0.8)
        axes[1].set_title(f"Top {top_k} Agencies by Total OT Spend")
        axes[1].set_xlabel("Total OT Paid ($)")
        axes[1].invert_yaxis()
        axes[1].xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"${x/1e6:.0f}M")
        )
    return _save(fig, output_dir / "top_agencies.png")


# ---------------------------------------------------------------------------
# 9. Feature correlation heatmap
# ---------------------------------------------------------------------------

def feature_correlation_heatmap(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Pearson correlation heatmap over the continuous payroll columns."""
    output_dir = output_dir or _default_output_dir()
    # Compute tenure on-the-fly (may not exist yet) so the heatmap matches notebook
    if "Tenure_Days" not in df.columns and "Agency Start Date" in df.columns:
        snapshot = pd.Timestamp("2025-12-31")
        df = df.copy()
        df["Tenure_Days"] = (snapshot - df["Agency Start Date"]).dt.days
    if "Annualized_Base_Salary" not in df.columns:
        # If the user passed a non-engineered frame, skip this panel rather than fail
        logger.info("Correlation heatmap skipped — Annualized_Base_Salary missing")
        return Path()

    corr_cols = [
        "Annualized_Base_Salary",
        "Regular Hours",
        "Regular Gross Paid",
        "OT Hours",
        "Total OT Paid",
        "Total Other Pay",
        "Tenure_Days",
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]

    fig, ax = plt.subplots(figsize=(9, 7))
    corr_mat = df[corr_cols].corr()
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
        mask=mask,
        square=True,
        linewidths=0.5,
    )
    ax.set_title("Feature Correlation Matrix (Pearson)", fontsize=13)
    return _save(fig, output_dir / "feature_correlation_heatmap.png")


# ---------------------------------------------------------------------------
# 10. Feature × target analyses
# ---------------------------------------------------------------------------

def overtime_risk_vs_features(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Box plots of 3 key features stratified by Overtime_Risk class."""
    output_dir = output_dir or _default_output_dir()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    features = [
        ("Annualized_Base_Salary", "Annualized Salary"),
        ("Regular Hours", "Regular Hours"),
        ("Tenure_Years", "Tenure (Years)"),
    ]
    for ax, (col, label) in zip(axes, features):
        if col not in df.columns:
            ax.set_visible(False)
            continue
        temp = df[df["Overtime_Risk"].isin(OVERTIME_ORDER)]
        grouped = [
            temp.loc[temp["Overtime_Risk"] == cls, col].dropna() for cls in OVERTIME_ORDER
        ]
        ax.boxplot(
            grouped,
            labels=OVERTIME_ORDER,
            patch_artist=True,
            boxprops=dict(facecolor="lightsteelblue", alpha=0.7),
            flierprops=dict(marker=".", alpha=0.1),
        )
        ax.set_title(f"{label} by Overtime Risk")
        ax.set_xlabel("Overtime Risk Class")
        ax.set_ylabel(label)
    fig.suptitle("Feature Distributions Across Overtime Risk Classes", fontsize=13)
    return _save(fig, output_dir / "overtime_risk_vs_features.png")


def category_vs_salary(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Bar chart — median annualised salary per job category."""
    output_dir = output_dir or _default_output_dir()
    fig, ax = plt.subplots(figsize=(12, 6))
    cat_salary = (
        df.groupby("Category")["Annualized_Base_Salary"]
        .median()
        .sort_values(ascending=False)
    )
    cat_salary.plot(
        kind="bar",
        ax=ax,
        color=sns.color_palette("viridis", len(cat_salary)),
        rot=30,
    )
    ax.set_title("Median Annualized Salary by Job Category", fontsize=13)
    ax.set_ylabel("Median Salary ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    return _save(fig, output_dir / "category_vs_salary.png")


def overtime_by_category(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Stacked horizontal bar — proportion of OT-risk classes per category."""
    output_dir = output_dir or _default_output_dir()
    ot_by_cat = (
        df.groupby(["Category", "Overtime_Risk"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=OVERTIME_ORDER)
    )
    ot_by_cat_pct = ot_by_cat.div(ot_by_cat.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(13, 7))
    ot_by_cat_pct.sort_values("High", ascending=False).plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=OVERTIME_COLORS,
    )
    ax.set_title("Overtime Risk Distribution within Job Categories (%)", fontsize=13)
    ax.set_xlabel("Percentage (%)")
    ax.legend(title="Overtime Risk", bbox_to_anchor=(1, 1))
    return _save(fig, output_dir / "overtime_by_category.png")


# ---------------------------------------------------------------------------
# 11. Leave Status analysis
# ---------------------------------------------------------------------------

def leave_status_report(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Side-by-side — Leave Status distribution and mean OT paid per status."""
    output_dir = output_dir or _default_output_dir()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    leave_counts = df["Leave Status as of June 30"].value_counts()
    leave_counts.plot(
        kind="bar",
        ax=axes[0],
        color=sns.color_palette("Set2"),
        rot=30,
    )
    axes[0].set_title("Leave Status Distribution")
    axes[0].set_ylabel("Count")

    if "Total OT Paid" in df.columns:
        df.groupby("Leave Status as of June 30")["Total OT Paid"].mean().sort_values().plot(
            kind="barh", ax=axes[1], color="coral", alpha=0.8
        )
        axes[1].set_title("Mean OT Paid by Leave Status")
        axes[1].set_xlabel("Mean Total OT Paid ($)")
    return _save(fig, output_dir / "leave_status_report.png")


# ---------------------------------------------------------------------------
# 12. Tenure engineering preview
# ---------------------------------------------------------------------------

def tenure_report(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Path:
    """Tenure histogram + median salary by tenure bucket."""
    output_dir = output_dir or _default_output_dir()
    snapshot = pd.Timestamp("2025-12-31")

    df = df.copy()
    if "Tenure_Years" not in df.columns:
        df["Tenure_Years"] = (snapshot - df["Agency Start Date"]).dt.days / 365.25
    if "Annualized_Base_Salary" not in df.columns:
        # Fall back to raw Base Salary to keep the panel meaningful
        df["Annualized_Base_Salary"] = df.get("Base Salary", 0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    df["Tenure_Years"].dropna().hist(
        bins=60, ax=axes[0], color="mediumpurple", alpha=0.75
    )
    axes[0].set_title("Tenure Distribution (Years)")
    axes[0].set_xlabel("Years")

    df["_tenure_bucket"] = pd.cut(
        df["Tenure_Years"],
        bins=[0, 1, 3, 5, 10, 20, 100],
        labels=["<1yr", "1-3", "3-5", "5-10", "10-20", ">20"],
    )
    df.groupby("_tenure_bucket")["Annualized_Base_Salary"].median().plot(
        kind="bar", ax=axes[1], color="mediumpurple", alpha=0.8, rot=0
    )
    axes[1].set_title("Median Annualized Salary by Tenure Bucket")
    axes[1].set_ylabel("Median Salary ($)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    return _save(fig, output_dir / "tenure_report.png")


# ---------------------------------------------------------------------------
# 13. Fiscal Year temporal trend
# ---------------------------------------------------------------------------

def fiscal_year_trend(
    df: pd.DataFrame, output_dir: Optional[Path] = None
) -> Optional[Path]:
    """Median salary and mean OT paid by fiscal year (skipped if only 1 year)."""
    output_dir = output_dir or _default_output_dir()
    if "Fiscal Year" not in df.columns or df["Fiscal Year"].nunique() <= 1:
        logger.info("Fiscal year trend skipped — only one year present")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if "Annualized_Base_Salary" in df.columns:
        df.groupby("Fiscal Year")["Annualized_Base_Salary"].median().plot(
            kind="bar", ax=axes[0], color="steelblue", rot=0
        )
        axes[0].set_title("Median Annualized Salary by Fiscal Year")
    if "Total OT Paid" in df.columns:
        df.groupby("Fiscal Year")["Total OT Paid"].mean().plot(
            kind="bar", ax=axes[1], color="tomato", rot=0
        )
        axes[1].set_title("Mean OT Paid by Fiscal Year")
    return _save(fig, output_dir / "fiscal_year_trend.png")


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

@dataclass
class EDAReport:
    """Return value of :func:`run_full_eda`.

    Attributes
    ----------
    output_dir:
        Folder where all PNGs / CSVs were written.
    artifacts:
        Mapping of analysis name → file path. Missing entries mean that
        particular analysis was skipped (e.g. single fiscal year).
    duplicates:
        Output of :func:`duplicate_report`.
    summary_csv:
        Path to a master CSV listing every artifact.
    """

    output_dir: Path
    artifacts: Dict[str, Path] = field(default_factory=dict)
    duplicates: Dict[str, int] = field(default_factory=dict)
    summary_csv: Optional[Path] = None


def run_full_eda(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
    engineer_features_for_plots: bool = True,
) -> EDAReport:
    """Run all 13 EDA analyses and write artifacts to disk.

    Parameters
    ----------
    df:
        Input DataFrame — ideally the output of
        :func:`preprocessing.initial_clean_from_raw` (raw + LLM category +
        overtime_risk). If the engineered columns (Annualized salary,
        Tenure_Years) aren't present, they are computed locally on a copy
        just for the plots that need them.
    output_dir:
        Directory for outputs. Defaults to ``artifacts/plots/eda/``.
    engineer_features_for_plots:
        When True, derive ``Annualized_Base_Salary``, ``Tenure_Years`` and
        ``Tenure_Days`` *on a copy* so the correlation / tenure / category
        panels can render. The original DataFrame is not mutated.

    Returns
    -------
    EDAReport
        Dataclass summarising every artifact produced.

    Example
    -------
    >>> raw = load_raw_dataset()
    >>> report = run_full_eda(raw)
    >>> list(report.artifacts.keys())[:3]
    ['missing_values', 'outlier', 'class_imbalance']
    """
    output_dir = output_dir or _default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = _prepare_for_eda(df)

    # Lightweight feature engineering copy — needed for correlation / salary
    # / tenure panels. We don't mutate the caller's DataFrame.
    df_plot = df
    if engineer_features_for_plots:
        from .preprocessing import add_annualized_base_salary, add_tenure_years

        df_plot = df.copy()
        if "Annualized_Base_Salary" not in df_plot.columns:
            df_plot = add_annualized_base_salary(df_plot)
        if "Tenure_Years" not in df_plot.columns and "Agency Start Date" in df_plot.columns:
            df_plot = add_tenure_years(df_plot)
        if "Tenure_Days" not in df_plot.columns and "Agency Start Date" in df_plot.columns:
            snapshot = pd.Timestamp("2025-12-31")
            df_plot["Tenure_Days"] = (snapshot - df_plot["Agency Start Date"]).dt.days

    report = EDAReport(output_dir=output_dir)

    schema_report(df).to_csv(output_dir / "schema.csv")
    report.artifacts["schema"] = output_dir / "schema.csv"

    missing = missing_value_report(df, output_dir)
    report.artifacts["missing_values"] = missing["plot"]

    report.duplicates = duplicate_report(df)

    report.artifacts["negative_audit"] = negative_value_report(df, output_dir)

    outlier = outlier_report(df, output_dir)
    report.artifacts["outlier"] = outlier["plot"]

    imbalance = class_imbalance_report(df, output_dir)
    report.artifacts["class_imbalance"] = imbalance["plot"]

    report.artifacts["numeric_distributions"] = plot_numeric_distributions(df, output_dir)
    report.artifacts["regular_hours_distribution"] = plot_regular_hours_distribution(
        df, output_dir
    )

    pay_basis = pay_basis_report(df, output_dir)
    report.artifacts["pay_basis"] = pay_basis["plot"]

    report.artifacts["borough"] = borough_report(df, output_dir)
    report.artifacts["top_agencies"] = top_agencies_report(df, output_dir=output_dir)

    corr_path = feature_correlation_heatmap(df_plot, output_dir)
    if corr_path.name:
        report.artifacts["feature_correlation"] = corr_path

    report.artifacts["overtime_vs_features"] = overtime_risk_vs_features(df_plot, output_dir)
    report.artifacts["category_vs_salary"] = category_vs_salary(df_plot, output_dir)
    report.artifacts["overtime_by_category"] = overtime_by_category(df_plot, output_dir)
    report.artifacts["leave_status"] = leave_status_report(df_plot, output_dir)
    report.artifacts["tenure"] = tenure_report(df_plot, output_dir)

    fy = fiscal_year_trend(df_plot, output_dir)
    if fy is not None:
        report.artifacts["fiscal_year_trend"] = fy

    summary_rows = [
        {"analysis": k, "path": str(v)} for k, v in report.artifacts.items()
    ]
    summary_rows.append(
        {"analysis": "duplicates", "path": f"duplicate_count={report.duplicates['duplicates']}"}
    )
    summary_csv = output_dir / "eda_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    report.summary_csv = summary_csv

    logger.info("EDA complete — %d artifacts written to %s", len(report.artifacts), output_dir)
    return report
