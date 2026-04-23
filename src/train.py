"""Training orchestration for all four model families.

Purpose:
    Provide three public entry points that reproduce the training loops from
    the five notebooks in ``Final_Notebooks/``:

    * :func:`train_tree_model` — the 4-step pipeline shared by LightGBM,
      Random Forest, and Logistic Regression (strategy selection -> grid
      search -> test eval -> artifact save).
    * :func:`train_lstm` — the temporal multi-task LSTM training loop with
      early stopping.
    * :func:`train_mmoe` — the Wide & Deep + MMoE training loop.

    Each entry point returns a dictionary summarizing what was trained and
    where the artifacts were saved.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .config import (
    CV_FOLDS,
    FEATURE_COLUMNS,
    LR_SUBSAMPLE_SIZE,
    LSTM_CONFIG,
    MMOE_CONFIG,
    PATHS,
    RANDOM_STATE,
    RESAMPLING_STRATEGIES,
    SCORING,
    TARGET_JOB_CATEGORY,
    TARGET_OVERTIME_RISK,
    TREE_MODEL_GRIDS,
    VALIDATION_SIZE,
)
from .data_loader import (
    build_sequences,
    load_processed_splits,
    split_features_targets,
    subsample,
)
from .evaluate import evaluate_predictions
from .models.lstm_model import PayrollSequenceDataset, TemporalMultiTaskLSTM
from .models.mmoe_model import WideDeepMMoE
from .models.tree_models import SUPPORTED_MODELS, build_tree_pipeline
from .preprocessing import compute_class_weights
from .utils import ensure_directories, get_logger, get_torch_device, set_seed, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Tree-based pipeline
# ---------------------------------------------------------------------------

def _select_best_strategy(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Tuple[str, Dict[str, float]]:
    """Fit each resampling strategy on the train split and score on validation.

    Mirrors Step 1 of the Final_Notebooks pipelines.
    """
    from sklearn.metrics import f1_score

    scores: Dict[str, float] = {}
    for strategy in RESAMPLING_STRATEGIES:
        with timer(f"{model_name}/{strategy} strategy eval"):
            pipeline = build_tree_pipeline(model_name, strategy=strategy)
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_val)
            scores[strategy] = float(f1_score(y_val, preds, average="macro"))
            logger.info(
                "%s / %s -> val macro-F1=%.4f",
                model_name,
                strategy,
                scores[strategy],
            )

    best = max(scores, key=scores.get)
    logger.info("Best strategy for %s: %s (F1=%.4f)", model_name, best, scores[best])
    return best, scores


def train_tree_model(
    model_name: str,
    target: str = TARGET_JOB_CATEGORY,
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    output_prefix: Optional[str] = None,
) -> Dict[str, object]:
    """Run the full 4-step pipeline for one tree / linear classifier.

    Parameters
    ----------
    model_name:
        One of :data:`models.tree_models.SUPPORTED_MODELS`.
    target:
        ``Category_Encoded`` or ``Overtime_Risk_Encoded``.
    train_df, test_df:
        Optional overrides. If omitted the persisted splits from
        ``Data/train_processed.csv`` and ``Data/test_processed.csv`` are used.
    output_prefix:
        Optional stem for saved artifacts. If ``None``, uses
        ``{model_name}_{target}``.

    Returns
    -------
    dict
        Summary with best hyperparameters, best strategy, CV/test macro-F1,
        strategy comparison scores, and the path to the saved model.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model '{model_name}'")
    ensure_directories()
    set_seed(RANDOM_STATE)

    if train_df is None or test_df is None:
        splits = load_processed_splits()
        train_df = splits["train"] if train_df is None else train_df
        test_df = splits["test"] if test_df is None else test_df

    X_train_full, y_train_full = split_features_targets(train_df, target=target)
    X_test, y_test = split_features_targets(test_df, target=target)

    if model_name == "logistic_regression":
        X_train_full, y_train_full = subsample(
            X_train_full, y_train_full, n_samples=LR_SUBSAMPLE_SIZE
        )

    # Step 1: strategy selection on a held-out validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SIZE,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )
    best_strategy, strategy_scores = _select_best_strategy(
        model_name, X_tr, y_tr, X_val, y_val
    )

    # Step 2: grid search with 5-fold CV using the winning strategy
    pipeline = build_tree_pipeline(model_name, strategy=best_strategy)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        pipeline,
        param_grid=TREE_MODEL_GRIDS[model_name],
        scoring=SCORING,
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        verbose=1,
    )
    with timer(f"{model_name} GridSearchCV"):
        grid.fit(X_train_full, y_train_full)

    cv_best_score = float(grid.best_score_)
    best_params = {k: v for k, v in grid.best_params_.items()}
    logger.info(
        "%s best CV macro-F1=%.4f with params %s", model_name, cv_best_score, best_params
    )

    # Step 3: evaluate on the untouched test set
    predictions = grid.predict(X_test)
    test_metrics = evaluate_predictions(y_test, predictions)
    logger.info(
        "%s test macro-F1=%.4f accuracy=%.4f",
        model_name,
        test_metrics["macro_f1"],
        test_metrics["accuracy"],
    )

    # Step 4: persist the fitted pipeline + metadata
    prefix = output_prefix or f"{model_name}_{target}"
    model_path = PATHS.saved_models_dir / f"{prefix}.joblib"
    metadata_path = PATHS.saved_models_dir / f"{prefix}_metadata.joblib"
    joblib.dump(grid.best_estimator_, model_path)
    metadata = {
        "model_name": model_name,
        "target": target,
        "best_strategy": best_strategy,
        "strategy_scores": strategy_scores,
        "best_params": best_params,
        "cv_best_macro_f1": cv_best_score,
        "test_metrics": test_metrics,
        "feature_columns": FEATURE_COLUMNS,
    }
    joblib.dump(metadata, metadata_path)

    logger.info("Saved model to %s", model_path)
    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "best_strategy": best_strategy,
        "best_params": best_params,
        "cv_macro_f1": cv_best_score,
        "test_metrics": test_metrics,
    }


# ---------------------------------------------------------------------------
# Deep learning helpers
# ---------------------------------------------------------------------------

def _train_one_epoch(
    model, loader, optimizer, criterion_cat, criterion_ot, alpha, beta, device, grad_clip
) -> float:
    """Train ``model`` for a single epoch, returning mean joint loss."""
    import torch

    model.train()
    running_loss = 0.0
    for batch in loader:
        x, y_cat, y_ot = [t.to(device, non_blocking=True) for t in batch]
        optimizer.zero_grad()
        out_cat, out_ot = model(x)
        loss = alpha * criterion_cat(out_cat, y_cat) + beta * criterion_ot(out_ot, y_ot)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        running_loss += loss.item() * x.size(0)
    return running_loss / len(loader.dataset)


def _evaluate_loader(model, loader, device) -> Dict[str, float]:
    """Collect predictions across a loader and compute per-task metrics."""
    import torch
    from sklearn.metrics import accuracy_score, f1_score

    model.eval()
    preds_cat: List[np.ndarray] = []
    preds_ot: List[np.ndarray] = []
    true_cat: List[np.ndarray] = []
    true_ot: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            x, y_cat, y_ot = [t.to(device, non_blocking=True) for t in batch]
            out_cat, out_ot = model(x)
            preds_cat.append(out_cat.argmax(-1).cpu().numpy())
            preds_ot.append(out_ot.argmax(-1).cpu().numpy())
            true_cat.append(y_cat.cpu().numpy())
            true_ot.append(y_ot.cpu().numpy())

    y_cat_true = np.concatenate(true_cat)
    y_ot_true = np.concatenate(true_ot)
    y_cat_pred = np.concatenate(preds_cat)
    y_ot_pred = np.concatenate(preds_ot)

    return {
        "category_accuracy": float(accuracy_score(y_cat_true, y_cat_pred)),
        "category_macro_f1": float(f1_score(y_cat_true, y_cat_pred, average="macro")),
        "overtime_accuracy": float(accuracy_score(y_ot_true, y_ot_pred)),
        "overtime_macro_f1": float(f1_score(y_ot_true, y_ot_pred, average="macro")),
    }


def train_lstm(
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    config: Optional[Dict[str, object]] = None,
    checkpoint_name: str = "best_temporal_lstm.pt",
) -> Dict[str, object]:
    """Train the temporal multi-task LSTM with early stopping.

    Parameters
    ----------
    train_df, test_df:
        Optional overrides. Defaults read the persisted processed splits.
    config:
        Optional overrides for :data:`LSTM_CONFIG`.
    checkpoint_name:
        Filename under :data:`PATHS.checkpoints_dir` for the best-epoch weights.

    Returns
    -------
    dict
        Best validation metrics, the path to the checkpoint, and the final
        epoch reached (useful when early stopping triggers).
    """
    import torch
    from torch.utils.data import DataLoader

    ensure_directories()
    set_seed(RANDOM_STATE)

    cfg = dict(LSTM_CONFIG)
    if config:
        cfg.update(config)

    if train_df is None or test_df is None:
        splits = load_processed_splits()
        train_df = splits["train"] if train_df is None else train_df
        test_df = splits["test"] if test_df is None else test_df

    # Notebook sorts by Fiscal Year before building sequences to get
    # a coarse temporal ordering.
    if "Fiscal Year" in train_df.columns:
        train_df = train_df.sort_values("Fiscal Year").reset_index(drop=True)
    if "Fiscal Year" in test_df.columns:
        test_df = test_df.sort_values("Fiscal Year").reset_index(drop=True)

    seq_len = int(cfg["sequence_length"])
    X_train, y_cat_train, y_ot_train = build_sequences(train_df, sequence_length=seq_len)
    X_val, y_cat_val, y_ot_val = build_sequences(test_df, sequence_length=seq_len)

    train_ds = PayrollSequenceDataset(X_train, y_cat_train, y_ot_train)
    val_ds = PayrollSequenceDataset(X_val, y_cat_val, y_ot_val)
    batch_size = int(cfg["batch_size"])

    device = get_torch_device()
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin, num_workers=0
    )

    model = TemporalMultiTaskLSTM(num_features=len(FEATURE_COLUMNS)).to(device)

    cat_weights = torch.as_tensor(
        compute_class_weights(y_cat_train, num_classes=10), device=device
    )
    ot_weights = torch.as_tensor(
        compute_class_weights(y_ot_train, num_classes=4), device=device
    )
    criterion_cat = torch.nn.CrossEntropyLoss(weight=cat_weights)
    criterion_ot = torch.nn.CrossEntropyLoss(weight=ot_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(cfg["lr_scheduler_factor"]),
        patience=int(cfg["lr_scheduler_patience"]),
    )

    best_score = -np.inf
    best_metrics: Dict[str, float] = {}
    epochs_no_improve = 0
    patience = int(cfg["early_stopping_patience"])
    min_delta = float(cfg["early_stopping_min_delta"])
    alpha = float(cfg["task_weight_category"])
    beta = float(cfg["task_weight_overtime"])
    grad_clip = float(cfg["gradient_clip"])

    checkpoint_path = PATHS.checkpoints_dir / checkpoint_name

    for epoch in range(1, int(cfg["epochs"]) + 1):
        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion_cat,
            criterion_ot,
            alpha,
            beta,
            device,
            grad_clip,
        )
        val_metrics = _evaluate_loader(model, val_loader, device)
        joint_f1 = 0.5 * (val_metrics["category_macro_f1"] + val_metrics["overtime_macro_f1"])
        scheduler.step(-joint_f1)

        logger.info(
            "LSTM epoch %03d | train_loss=%.4f | cat F1=%.4f | ot F1=%.4f | joint=%.4f",
            epoch,
            train_loss,
            val_metrics["category_macro_f1"],
            val_metrics["overtime_macro_f1"],
            joint_f1,
        )

        if joint_f1 > best_score + min_delta:
            best_score = joint_f1
            best_metrics = {**val_metrics, "epoch": epoch, "joint_macro_f1": joint_f1}
            torch.save(model.state_dict(), checkpoint_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

    return {
        "checkpoint_path": str(checkpoint_path),
        "best_validation_metrics": best_metrics,
    }


def _build_focal_loss(
    class_weights: "np.ndarray",
    gamma: float,
    label_smoothing: float,
    device: "torch.device",
):
    """Create a focal-loss-with-label-smoothing criterion.

    Uses the standard focal-loss formulation ``FL = (1-p_t)^γ · CE`` combined
    with label smoothing inside ``nn.CrossEntropyLoss``. Class weights are
    capped before being passed in (the notebook caps them at 5.0).
    """
    import torch

    weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=device)

    class _FocalCE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ce = torch.nn.CrossEntropyLoss(
                weight=weight_tensor,
                label_smoothing=label_smoothing,
                reduction="none",
            )
            self.gamma = gamma

        def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            ce = self.ce(logits, target)
            pt = torch.softmax(logits, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1)
            focal = (1.0 - pt).clamp(min=1e-6).pow(self.gamma) * ce
            return focal.mean()

    return _FocalCE().to(device)


def _build_weighted_sampler(
    y_labels: "np.ndarray",
    num_classes: int,
    power: float,
    epoch_mult: float,
):
    """Return a :class:`WeightedRandomSampler` balancing rare classes per mini-batch."""
    import torch
    from torch.utils.data import WeightedRandomSampler

    counts = np.bincount(y_labels, minlength=num_classes).astype(np.float64)
    class_w = 1.0 / np.power(counts + 1e-6, power)
    class_w = class_w / class_w.sum() * num_classes
    sample_w = class_w[y_labels]
    num_samples = int(len(y_labels) * epoch_mult)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_w, dtype=torch.float64),
        num_samples=num_samples,
        replacement=True,
    ), class_w


def train_mmoe(
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    val_df: Optional[pd.DataFrame] = None,
    config: Optional[Dict[str, object]] = None,
    checkpoint_name: str = "best_widedeep_ple.pt",
) -> Dict[str, object]:
    """Train the Wide & Deep + PLE model from the MMoE notebook.

    Implements the notebook's recipe:

    - Train a WeightedRandomSampler-balanced DataLoader (``power=0.5``).
    - Focal loss with label smoothing and capped class weights.
    - AdamW + gradient clipping; early stopping on joint macro-F1.
    - Mixed-precision (AMP) automatically enabled on CUDA devices.

    Parameters
    ----------
    train_df, val_df, test_df:
        Optional overrides. By default this uses an 80/20 split of the
        persisted train/test CSVs and carves a ``val_size`` slice out of
        ``train_df`` for early stopping.
    config:
        Optional overrides merged over :data:`MMOE_CONFIG`.
    checkpoint_name:
        Filename under :data:`PATHS.checkpoints_dir` for the best weights.

    Returns
    -------
    dict
        Best validation metrics and the path to the saved weights.
    """
    import contextlib

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ensure_directories()
    set_seed(RANDOM_STATE)

    cfg = dict(MMOE_CONFIG)
    if config:
        cfg.update(config)

    if train_df is None or test_df is None:
        splits = load_processed_splits()
        train_df = splits["train"] if train_df is None else train_df
        test_df = splits["test"] if test_df is None else test_df

    # Carve a val slice out of train_df for early stopping (matches notebook's 70/10/20).
    if val_df is None:
        val_size_of_train = float(cfg["val_size"]) / (1.0 - float(cfg["test_size"]))
        train_df, val_df = train_test_split(
            train_df,
            test_size=val_size_of_train,
            random_state=RANDOM_STATE,
            stratify=train_df[TARGET_JOB_CATEGORY],
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)

    X_train = train_df[FEATURE_COLUMNS].to_numpy(np.float32)
    y_cat_train = train_df[TARGET_JOB_CATEGORY].to_numpy(np.int64)
    y_ot_train = train_df[TARGET_OVERTIME_RISK].to_numpy(np.int64)
    X_val = val_df[FEATURE_COLUMNS].to_numpy(np.float32)
    y_cat_val = val_df[TARGET_JOB_CATEGORY].to_numpy(np.int64)
    y_ot_val = val_df[TARGET_OVERTIME_RISK].to_numpy(np.int64)

    train_ds = TensorDataset(
        torch.as_tensor(X_train), torch.as_tensor(y_cat_train), torch.as_tensor(y_ot_train)
    )
    val_ds = TensorDataset(
        torch.as_tensor(X_val), torch.as_tensor(y_cat_val), torch.as_tensor(y_ot_val)
    )

    # Weighted sampler balances rare-class draws per mini-batch.
    sampler, _ = _build_weighted_sampler(
        y_cat_train,
        num_classes=10,
        power=float(cfg["sampler_power"]),
        epoch_mult=float(cfg["sampler_epoch_mult"]),
    )
    batch_size = int(cfg["batch_size"])
    device = get_torch_device()
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, pin_memory=pin, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin, num_workers=0
    )

    model = WideDeepMMoE().to(device)  # alias → WideDeepPLE with MMOE_CONFIG defaults

    cap = float(cfg["class_weight_cap"])
    cat_weights = np.clip(compute_class_weights(y_cat_train, num_classes=10), None, cap)
    ot_weights = np.clip(compute_class_weights(y_ot_train, num_classes=4), None, cap)

    criterion_cat = _build_focal_loss(
        cat_weights,
        gamma=float(cfg["focal_gamma"]),
        label_smoothing=float(cfg["label_smoothing"]),
        device=device,
    )
    criterion_ot = _build_focal_loss(
        ot_weights,
        gamma=float(cfg["focal_gamma"]),
        label_smoothing=float(cfg["label_smoothing"]),
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg.get("scheduler_T_max", cfg["epochs"]))
    )

    use_amp = bool(cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_score = -np.inf
    best_metrics: Dict[str, float] = {}
    epochs_no_improve = 0
    patience = int(cfg["patience"])
    min_delta = float(cfg["min_delta"])
    alpha = float(cfg["task_weight_category"])
    beta = float(cfg["task_weight_overtime"])
    grad_clip = float(cfg["gradient_clip"])
    checkpoint_path = PATHS.checkpoints_dir / checkpoint_name

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0
        for batch in train_loader:
            x, y_cat, y_ot = [t.to(device, non_blocking=True) for t in batch]
            optimizer.zero_grad()
            amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
            with amp_ctx:
                out_cat, out_ot = model(x)
                loss = alpha * criterion_cat(out_cat, y_cat) + beta * criterion_ot(out_ot, y_ot)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            running_loss += loss.item() * x.size(0)
            n_samples += x.size(0)
        scheduler.step()
        train_loss = running_loss / max(n_samples, 1)

        val_metrics = _evaluate_loader(model, val_loader, device)
        joint_f1 = 0.5 * (val_metrics["category_macro_f1"] + val_metrics["overtime_macro_f1"])

        logger.info(
            "PLE  epoch %03d | train_loss=%.4f | cat F1=%.4f | ot F1=%.4f | joint=%.4f",
            epoch,
            train_loss,
            val_metrics["category_macro_f1"],
            val_metrics["overtime_macro_f1"],
            joint_f1,
        )

        if joint_f1 > best_score + min_delta:
            best_score = joint_f1
            best_metrics = {**val_metrics, "epoch": epoch, "joint_macro_f1": joint_f1}
            torch.save(model.state_dict(), checkpoint_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

    return {
        "checkpoint_path": str(checkpoint_path),
        "best_validation_metrics": best_metrics,
    }


def persist_summary(summary: Dict[str, object], filename: str) -> Path:
    """Write a JSON summary into ``src/artifacts/logs/``.

    Parameters
    ----------
    summary:
        JSON-serializable dictionary of results.
    filename:
        Output filename (``.json`` suffix is recommended).

    Returns
    -------
    pathlib.Path
        The written path.
    """
    ensure_directories()
    path = PATHS.logs_dir / filename
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return path
