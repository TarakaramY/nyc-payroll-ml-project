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


def plot_per_class_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    title: str = "Per-class F1",
    output_path: Optional[Path] = None,
) -> Path:
    """Horizontal bar chart of per-class F1 — macro-F1 hides class-level issues.

    Parameters
    ----------
    y_true, y_pred:
        Integer label sequences.
    class_names:
        Names of length ``num_classes``.
    title, output_path:
        Plot title and optional override for the output PNG path.

    Returns
    -------
    pathlib.Path
        Location of the saved PNG.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    ensure_directories()
    labels = sorted(set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist()))
    f1_per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    names = [class_names[i] if i < len(class_names) else str(i) for i in labels]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(labels))))
    bars = ax.barh(names, f1_per, color=sns.color_palette("viridis", len(labels)))
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score")
    ax.set_title(title, fontweight="bold")
    for b, v in zip(bars, f1_per):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    plt.tight_layout()

    if output_path is None:
        slug = title.lower().replace(" ", "_").replace("/", "_")
        output_path = PATHS.plots_dir / f"{slug}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Per-class F1 saved to %s", output_path)
    return output_path


def plot_one_vs_rest_roc(
    fitted_pipeline,
    X_test: pd.DataFrame,
    y_test: Sequence[int],
    class_names: Sequence[str],
    title: str = "One-vs-Rest ROC",
    output_path: Optional[Path] = None,
) -> Path:
    """One-vs-Rest ROC curves + macro-AUC annotation.

    Uses ``predict_proba`` on the fitted pipeline. Raises ``AttributeError``
    if the underlying classifier does not expose probability estimates.

    Parameters
    ----------
    fitted_pipeline:
        Any sklearn-compatible fitted estimator with ``predict_proba``.
    X_test, y_test:
        Test features and labels.
    class_names:
        Ordered class-name list (must align with integer encoding).
    title, output_path:
        Plot title and optional override for the output PNG.

    Returns
    -------
    pathlib.Path
        Path to the saved PNG.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import auc, roc_curve
    from sklearn.preprocessing import label_binarize

    ensure_directories()
    classes = sorted(set(np.asarray(y_test).tolist()))
    y_bin = label_binarize(y_test, classes=classes)
    y_proba = fitted_pipeline.predict_proba(X_test)

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("tab10", len(classes))
    aucs = []
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        auc_i = auc(fpr, tpr)
        aucs.append(auc_i)
        name = class_names[cls] if cls < len(class_names) else f"class {cls}"
        ax.plot(fpr, tpr, color=palette[i], linewidth=1.8, label=f"{name} (AUC={auc_i:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    macro_auc = float(np.mean(aucs))
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title} (macro AUC={macro_auc:.3f})", fontweight="bold")
    ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout()

    if output_path is None:
        slug = title.lower().replace(" ", "_").replace("/", "_")
        output_path = PATHS.plots_dir / f"{slug}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("OvR ROC saved to %s (macro AUC=%.3f)", output_path, macro_auc)
    return output_path


def plot_cv_train_val_gap(
    cv_results: Dict[str, np.ndarray],
    param_x: str,
    param_y: str,
    title: str = "CV Train-Val Gap",
    output_path: Optional[Path] = None,
) -> Path:
    """Heatmap of the (train − val) macro-F1 gap across two GridSearch params.

    Parameters
    ----------
    cv_results:
        ``GridSearchCV.cv_results_`` dict (needs ``mean_train_score`` and
        ``mean_test_score``, so the grid must have been fit with
        ``return_train_score=True``).
    param_x, param_y:
        Parameter names (as used in the grid — no ``classifier__`` prefix
        stripping is done). The heatmap sweeps ``param_x`` along the columns
        and ``param_y`` along the rows.
    title, output_path:
        Plot title and optional override for the output PNG.

    Returns
    -------
    pathlib.Path
        Path to the saved PNG.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    ensure_directories()
    res = pd.DataFrame(cv_results)
    res["gap"] = res["mean_train_score"] - res["mean_test_score"]

    px, py = f"param_{param_x}", f"param_{param_y}"
    if px not in res.columns or py not in res.columns:
        raise KeyError(f"GridSearchCV results do not contain both {px} and {py}")

    pivot = res.pivot_table(index=py, columns=px, values="gap", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="Reds", ax=ax, cbar_kws={"label": "Train − Val F1"})
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()

    if output_path is None:
        slug = title.lower().replace(" ", "_").replace("/", "_")
        output_path = PATHS.plots_dir / f"{slug}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("CV gap heatmap saved to %s", output_path)
    return output_path


def plot_performance_progression(
    stages: Dict[str, float],
    title: str = "Performance Progression",
    output_path: Optional[Path] = None,
) -> Path:
    """Bar chart showing Baseline → Winning strategy → Tuned → Test macro-F1.

    Parameters
    ----------
    stages:
        Ordered dict mapping stage name to macro-F1.
    title, output_path:
        Plot title and optional override for the output PNG.

    Returns
    -------
    pathlib.Path
        Path to the saved PNG.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_directories()
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(stages.keys())
    values = list(stages.values())
    palette = ["#c6c6c6", "#1f77b4", "#2ca02c", "#d62728"][: len(stages)]
    bars = ax.bar(range(len(names)), values, color=palette)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, max(max(values) * 1.25, 0.1))
    ax.set_ylabel("Macro F1")
    ax.set_title(title, fontweight="bold")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    if output_path is None:
        slug = title.lower().replace(" ", "_").replace("/", "_")
        output_path = PATHS.plots_dir / f"{slug}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Progression plot saved to %s", output_path)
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
