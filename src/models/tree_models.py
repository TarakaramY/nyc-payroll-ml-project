"""Tree-based and linear classifiers wrapped in an imblearn pipeline.

Purpose:
    Consolidate the LightGBM, Random Forest, and Logistic Regression
    pipelines from ``Final_Notebooks/*_Pipeline.ipynb``. Each pipeline has
    three interchangeable parts:

    1. An optional resampler (None / RandomUnderSampler / SMOTE).
    2. A StandardScaler (kept for every model — cheap and required by LR).
    3. The classifier.

    Keeping the resampler *inside* the pipeline ensures it is re-fit per
    cross-validation fold, avoiding synthetic-data leakage.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import (
    RANDOM_STATE,
    SMOTE_K_NEIGHBORS,
    SMOTE_SAMPLING_RATIO,
    TREE_MODEL_FIXED_PARAMS,
)


def _smote_multiclass_strategy(y: np.ndarray) -> Dict[int, int]:
    """Build a per-class SMOTE target count at :data:`SMOTE_SAMPLING_RATIO` of majority.

    Classes already at or above the target remain untouched — SMOTE refuses
    to oversample a class to fewer samples than it already has.
    """
    counts = Counter(np.asarray(y).tolist())
    majority = max(counts.values())
    target = int(majority * SMOTE_SAMPLING_RATIO)
    return {cls: max(n, target) for cls, n in counts.items()}


SUPPORTED_MODELS = ("lightgbm", "random_forest", "logistic_regression")
SUPPORTED_STRATEGIES = ("baseline", "balanced", "undersample", "smote")


def get_base_classifier(model_name: str, balanced: bool = False):
    """Instantiate a scikit-learn-compatible classifier.

    Parameters
    ----------
    model_name:
        One of ``{"lightgbm", "random_forest", "logistic_regression"}``.
    balanced:
        If ``True``, set ``class_weight='balanced'``. LightGBM interprets
        this via its own ``class_weight`` argument.

    Returns
    -------
    sklearn estimator
        A fresh estimator ready to be wrapped in an :class:`ImbPipeline`.

    Raises
    ------
    ValueError
        If ``model_name`` is not one of :data:`SUPPORTED_MODELS`.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. Expected one of {SUPPORTED_MODELS}."
        )

    fixed = dict(TREE_MODEL_FIXED_PARAMS[model_name])

    if model_name == "lightgbm":
        if balanced:
            fixed["class_weight"] = "balanced"
        return LGBMClassifier(**fixed)
    if model_name == "random_forest":
        if balanced:
            fixed["class_weight"] = "balanced"
        return RandomForestClassifier(**fixed)
    # logistic_regression
    if balanced:
        fixed["class_weight"] = "balanced"
    return LogisticRegression(**fixed)


def get_resampler(strategy: str, random_state: int = RANDOM_STATE):
    """Return the resampler corresponding to a Step-1 strategy name.

    Parameters
    ----------
    strategy:
        One of :data:`SUPPORTED_STRATEGIES`. Both ``"baseline"`` and
        ``"balanced"`` return ``None`` because they live inside the classifier
        rather than an imblearn transformer.
    random_state:
        RNG seed shared with the classifier for reproducibility.

    Returns
    -------
    imblearn sampler or None
        ``RandomUnderSampler``, ``SMOTE``, or ``None``.
    """
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{strategy}'. Expected one of {SUPPORTED_STRATEGIES}."
        )
    if strategy in ("baseline", "balanced"):
        return None
    if strategy == "undersample":
        return RandomUnderSampler(random_state=random_state)
    # SMOTE needs a callable for multi-class to target 70% of the majority
    # class count per minority. For binary problems the callable still
    # resolves to the right dict (majority stays, minority is oversampled).
    return SMOTE(
        sampling_strategy=_smote_multiclass_strategy,
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=random_state,
    )


def build_tree_pipeline(
    model_name: str,
    strategy: str = "baseline",
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    """Assemble the full ``scaler -> (resampler) -> classifier`` pipeline.

    Parameters
    ----------
    model_name:
        One of :data:`SUPPORTED_MODELS`.
    strategy:
        Resampling strategy — see :data:`SUPPORTED_STRATEGIES`.
    random_state:
        RNG seed.

    Returns
    -------
    imblearn.pipeline.Pipeline
        Pipeline with steps named ``scaler``, optionally ``resampler``, and
        ``classifier`` (the last name matches the prefix expected by the
        hyperparameter grids in :data:`config.TREE_MODEL_GRIDS`).

    Example
    -------
    >>> pipeline = build_tree_pipeline("lightgbm", strategy="smote")
    >>> pipeline.named_steps["classifier"]
    LGBMClassifier(...)
    """
    steps = [("scaler", StandardScaler(with_mean=False))]

    resampler = get_resampler(strategy, random_state=random_state)
    if resampler is not None:
        steps.append(("resampler", resampler))

    classifier = get_base_classifier(
        model_name,
        balanced=(strategy == "balanced"),
    )
    steps.append(("classifier", classifier))
    return ImbPipeline(steps=steps)
