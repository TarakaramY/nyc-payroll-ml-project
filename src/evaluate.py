"""Evaluation metrics, plots, and SHAP explainability.

Purpose:
    Centralize the evaluation routines used across every pipeline notebook —
    macro-F1 / accuracy / precision / recall, confusion matrix plots, and
    SHAP feature importance summaries.

Usage:
    metrics = evaluate_predictions(y_true, y_pred)
    plot_confusion_matrix(y_true, y_pred, class_names)
    explain_tree_model(pipeline, X_sample, feature_names)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .config import (
    JOB_CATEGORIES,
    OVERTIME_RISK_LEVELS,
    PATHS,
    SHAP_SAMPLE_SIZE,
    SHAP_TOP_FEATURES,
    TARGET_JOB_CATEGORY,
)
from .utils import ensure_directories, get_logger

logger = get_logger(__name__)


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, float]:
    """Compute aggregate classification metrics.

    Parameters
    ----------
    y_true, y_pred:
        Integer label sequences of the same length.

    Returns
    -------
    dict
        ``accuracy``, ``macro_f1``, ``weighted_f1``, ``macro_precision``,
        ``macro_recall`` — all floats in [0, 1].

    Example
    -------
    >>> evaluate_predictions([0, 1, 1], [0, 1, 0])
    {'accuracy': 0.666..., 'macro_f1': 0.555..., ...}
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def print_classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    target_names: Optional[Sequence[str]] = None,
) -> str:
    """Log and return the scikit-learn classification report.

    Parameters
    ----------
    y_true, y_pred:
        Integer labels.
    target_names:
        Optional names aligned to the integer encoding.

    Returns
    -------
    str
        The multi-line report text.
    """
    report = classification_report(
        y_true, y_pred, target_names=target_names, zero_division=0
    )
    logger.info("\n%s", report)
    return report


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    title: str = "Confusion Matrix",
    output_path: Optional[Path] = None,
    normalize: bool = True,
) -> Path:
    """Save a confusion matrix heatmap to disk.

    Parameters
    ----------
    y_true, y_pred:
        Integer labels.
    class_names:
        Names shown on the plot axes (length == num_classes).
    title:
        Plot title.
    output_path:
        Destination file. Defaults to ``{plots_dir}/{slug(title)}.png``.
    normalize:
        If ``True``, normalize rows so each row sums to 1.

    Returns
    -------
    pathlib.Path
        The file path where the plot was written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    ensure_directories()
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()

    if output_path is None:
        slug = title.lower().replace(" ", "_").replace("/", "_")
        output_path = PATHS.plots_dir / f"{slug}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved to %s", output_path)
    return output_path


def explain_tree_model(
    pipeline,
    X_sample: pd.DataFrame,
    feature_names: Optional[Sequence[str]] = None,
    output_path: Optional[Path] = None,
    top_k: int = SHAP_TOP_FEATURES,
) -> Path:
    """Generate a SHAP beeswarm summary plot for a fitted pipeline.

    Uses ``TreeExplainer`` for tree-based classifiers and ``LinearExplainer``
    for logistic regression.

    Parameters
    ----------
    pipeline:
        Fitted ``imblearn`` pipeline (``scaler -> [resampler ->] classifier``).
    X_sample:
        Samples to explain. Pass a subsample (~2,000 rows) to keep runtime
        reasonable.
    feature_names:
        Names for plot axes; defaults to ``X_sample.columns``.
    output_path:
        Where to save the PNG. Defaults to a file under
        :data:`PATHS.plots_dir`.
    top_k:
        Number of features to display.

    Returns
    -------
    pathlib.Path
        The saved plot path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    ensure_directories()
    classifier = pipeline.named_steps["classifier"]
    scaler = pipeline.named_steps.get("scaler")
    feature_names = list(feature_names) if feature_names is not None else list(X_sample.columns)

    if len(X_sample) > SHAP_SAMPLE_SIZE:
        X_sample = X_sample.sample(SHAP_SAMPLE_SIZE, random_state=42)

    X_scaled = scaler.transform(X_sample) if scaler is not None else X_sample.to_numpy()

    is_linear = classifier.__class__.__name__.lower().startswith("logisticregression")
    if is_linear:
        explainer = shap.LinearExplainer(classifier, X_scaled)
    else:
        explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(X_scaled)
    # Multi-class models return a list of arrays — aggregate mean |shap|
    if isinstance(shap_values, list):
        shap_array = np.mean([np.abs(v) for v in shap_values], axis=0)
    else:
        shap_array = np.abs(shap_values)

    fig = plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_array,
        features=X_scaled,
        feature_names=feature_names,
        max_display=top_k,
        plot_type="bar",
        show=False,
    )
    if output_path is None:
        clf_name = classifier.__class__.__name__.lower()
        output_path = PATHS.plots_dir / f"shap_{clf_name}.png"
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("SHAP summary saved to %s", output_path)
    return output_path


def evaluate_saved_model(
    model_path: Path,
    test_df: pd.DataFrame,
    target: str = TARGET_JOB_CATEGORY,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Load a persisted joblib model and evaluate it on a test DataFrame.

    Parameters
    ----------
    model_path:
        Path to a joblib-serialized pipeline.
    test_df:
        Processed test DataFrame.
    target:
        Target column to evaluate against.
    class_names:
        Optional class name list (defaults to the global label list).

    Returns
    -------
    dict
        ``{"metrics": ..., "confusion_matrix_path": ..., "classification_report": ...}``.
    """
    from .data_loader import split_features_targets

    pipeline = joblib.load(model_path)
    X_test, y_test = split_features_targets(test_df, target=target)
    preds = pipeline.predict(X_test)
    metrics = evaluate_predictions(y_test, preds)

    if class_names is None:
        class_names = (
            JOB_CATEGORIES if target == TARGET_JOB_CATEGORY else OVERTIME_RISK_LEVELS
        )
    report = print_classification_report(y_test, preds, target_names=class_names)
    plot_path = plot_confusion_matrix(
        y_test,
        preds,
        class_names=class_names,
        title=f"{Path(model_path).stem} - {target}",
    )
    return {
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix_path": str(plot_path),
    }
