"""Centralized configuration for the NYC Payroll ML pipeline.

Purpose:
    Single source of truth for filesystem paths, feature lists, target labels,
    and hyperparameter grids used across every module. All paths are resolved
    relative to the project root so the pipeline works regardless of where it
    is checked out.

Usage:
    from src.config import PATHS, FEATURE_COLUMNS, TREE_MODEL_GRIDS
    df = pd.read_csv(PATHS.train_processed)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    """Filesystem paths used throughout the pipeline.

    All attributes are absolute ``Path`` objects derived from
    :data:`PROJECT_ROOT` so notebooks, scripts, and unit tests can share them
    without hardcoding user-specific directories.
    """

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dataset: Path = PROJECT_ROOT / "data" / "Updated_Dataset.csv"
    cleaned_dataset: Path = PROJECT_ROOT / "data" / "Dataset_Removing_NA.csv"
    full_processed: Path = PROJECT_ROOT / "data" / "full_processed.csv"
    train_processed: Path = PROJECT_ROOT / "data" / "train_processed.csv"
    test_processed: Path = PROJECT_ROOT / "data" / "test_processed.csv"
    saved_models_dir: Path = PROJECT_ROOT / "artifacts" / "saved_models"
    checkpoints_dir: Path = PROJECT_ROOT / "artifacts" / "checkpoints"
    plots_dir: Path = PROJECT_ROOT / "artifacts" / "plots"
    logs_dir: Path = PROJECT_ROOT / "artifacts" / "logs"


PATHS = Paths()


# ---------------------------------------------------------------------------
# Target / label schemas
# ---------------------------------------------------------------------------

# 10-class job category labels (stable integer encoding used throughout)
JOB_CATEGORIES: List[str] = [
    "Administrative/Clerical",
    "Civil Services/Public Safety",
    "Education",
    "Finance/Legal",
    "Healthcare",
    "Management/Executive",
    "Other",
    "Skilled Trades/Maintenance",
    "Social/Community Services",
    "Technical/IT",
]

# 4-class ordinal overtime risk (ordered low -> high)
OVERTIME_RISK_LEVELS: List[str] = ["No Overtime", "Low", "Medium", "High"]

TARGET_JOB_CATEGORY = "Category_Encoded"
TARGET_OVERTIME_RISK = "Overtime_Risk_Encoded"

# Column name used in the raw dataset (prior to label encoding)
RAW_CATEGORY_COL = "Category"
RAW_OVERTIME_COL = "Overtime_Risk"


# ---------------------------------------------------------------------------
# Feature set produced by preprocessing.py (matches columns in
# train_processed.csv / test_processed.csv)
# ---------------------------------------------------------------------------

NUMERIC_FEATURES: List[str] = [
    "Fiscal Year",
    "Regular Hours",
    "Regular Gross Paid",
    "Total Other Pay",
    "Annualized_Base_Salary",
    "Tenure_Years",
    "Has_Regular_Hours",
    "Log_Annualized_Base_Salary",
    "Log_Regular_Gross_Paid",
    "Log_Total_Other_Pay",
    "Log_Regular_Hours",
]

BOROUGH_COLUMNS: List[str] = [
    "Work Location Borough_BRONX",
    "Work Location Borough_BROOKLYN",
    "Work Location Borough_MANHATTAN",
    "Work Location Borough_OTHER",
    "Work Location Borough_QUEENS",
    "Work Location Borough_RICHMOND",
]

LEAVE_STATUS_COLUMNS: List[str] = [
    "Leave Status as of June 30_ACTIVE",
    "Leave Status as of June 30_CEASED",
    "Leave Status as of June 30_ON LEAVE",
    "Leave Status as of June 30_ON SEPARATION LEAVE",
    "Leave Status as of June 30_SEASONAL",
]

PAY_BASIS_COLUMNS: List[str] = [
    "Pay Basis_Prorated Annual",
    "Pay Basis_per Annum",
    "Pay Basis_per Day",
    "Pay Basis_per Hour",
]

AGGREGATE_FEATURES: List[str] = [
    "Agency_Frequency",
    "Agency_AvgOT_Risk",
    "Agency_AvgCategory",
]

FEATURE_COLUMNS: List[str] = (
    NUMERIC_FEATURES
    + BOROUGH_COLUMNS
    + LEAVE_STATUS_COLUMNS
    + PAY_BASIS_COLUMNS
    + AGGREGATE_FEATURES
)


# ---------------------------------------------------------------------------
# Split / reproducibility
# ---------------------------------------------------------------------------

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
VALIDATION_SIZE: float = 0.15  # used in the Step-1 strategy selection split
CV_FOLDS: int = 5
SCORING: str = "f1_macro"

# Snapshot date used to derive Tenure_Years
SNAPSHOT_DATE: str = "2025-12-31"


# ---------------------------------------------------------------------------
# Tree-based hyperparameter grids (GridSearchCV)
# ---------------------------------------------------------------------------

TREE_MODEL_GRIDS: Dict[str, Dict[str, list]] = {
    "lightgbm": {
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__num_leaves": [31, 63],
        "classifier__max_depth": [-1, 15],
    },
    "random_forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [15, 25],
        "classifier__min_samples_leaf": [1, 5],
    },
    "logistic_regression": {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__penalty": ["l1", "l2"],
    },
}

TREE_MODEL_FIXED_PARAMS: Dict[str, Dict[str, object]] = {
    "lightgbm": {
        "n_estimators": 200,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    },
    "random_forest": {
        "min_samples_split": 5,
        "max_features": "sqrt",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "logistic_regression": {
        "solver": "saga",
        "max_iter": 500,
        "tol": 1e-2,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
}

# Resampling strategies evaluated in Step 1 of each pipeline.
RESAMPLING_STRATEGIES: List[str] = ["baseline", "balanced", "undersample", "smote"]
SMOTE_SAMPLING_RATIO: float = 0.70  # minority classes resampled to 70% of majority
SMOTE_K_NEIGHBORS: int = 5

# Logistic regression is trained on a subsample to keep grid search tractable
LR_SUBSAMPLE_SIZE: int = 150_000


# ---------------------------------------------------------------------------
# Temporal LSTM configuration
# ---------------------------------------------------------------------------

LSTM_CONFIG: Dict[str, object] = {
    "sequence_length": 5,
    "projection_dim": 64,
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.35,
    "batch_size": 2048,
    "epochs": 100,
    "early_stopping_patience": 25,
    "early_stopping_min_delta": 1e-4,
    "learning_rate": 7e-4,
    "weight_decay": 5e-4,
    "gradient_clip": 1.0,
    "lr_scheduler_factor": 0.5,
    "lr_scheduler_patience": 10,
    "task_weight_category": 1.0,
    "task_weight_overtime": 1.0,
}


# ---------------------------------------------------------------------------
# Wide & Deep + MMoE configuration
# ---------------------------------------------------------------------------

MMOE_CONFIG: Dict[str, object] = {
    # Values below match the WideDeep_MMoE_Training.ipynb CONFIG cell.
    # Used by src.models.mmoe_model.WideDeepPLE (and its backwards-compat
    # alias WideDeepMMoE).
    "deep_layers": [512, 256, 128],
    "cross_layers": 3,
    "num_shared_experts": 4,
    "num_task_experts": 2,
    "num_ple_layers": 2,
    "expert_hidden": 192,
    "tower_hidden": 192,
    "dropout": 0.20,
    "gate_temperature": 1.0,
    # Focal loss + label smoothing
    "focal_gamma": 1.0,
    "label_smoothing": 0.05,
    "class_weight_cap": 5.0,
    # Weighted random sampler (replaces SMOTE for deep nets)
    "sampler_power": 0.5,
    "sampler_epoch_mult": 1.0,
    # Training
    "batch_size": 4096,
    "epochs": 100,              # early-stopped around epoch ~46 in the notebook
    "patience": 20,
    "min_delta": 1e-4,
    "learning_rate": 5e-4,
    "weight_decay": 2e-4,
    "gradient_clip": 1.0,
    "warmup_epochs": 3,
    "task_weight_category": 1.0,
    "task_weight_overtime": 1.0,
    # Split ratios (70/10/20 stratified as in the notebook)
    "train_size": 0.70,
    "val_size": 0.10,
    "test_size": 0.20,
    # AMP (auto-disabled when CUDA is unavailable)
    "use_amp": True,
}


# ---------------------------------------------------------------------------
# SHAP / explainability
# ---------------------------------------------------------------------------

SHAP_SAMPLE_SIZE: int = 2000
SHAP_TOP_FEATURES: int = 15
