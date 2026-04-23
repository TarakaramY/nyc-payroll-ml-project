"""Shared utilities: logging, seeding, directory management, and timing.

Purpose:
    House small cross-cutting helpers that every module in the pipeline
    depends on. Keeping them here prevents circular imports between
    ``data_loader``, ``preprocessing``, and the model modules.
"""

from __future__ import annotations

import logging
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from .config import PATHS


_LOGGER_CONFIGURED = False


def get_logger(name: str = "payroll_ml", log_file: Optional[Path] = None) -> logging.Logger:
    """Return a configured logger that writes to stdout (and optionally a file).

    Parameters
    ----------
    name:
        Logger name. Calls with the same name return the same logger.
    log_file:
        Optional path to also tee log output to disk. If ``None`` the logger
        only streams to stdout.

    Returns
    -------
    logging.Logger
        A logger configured once per process with INFO level and a
        timestamped formatter.

    Example
    -------
    >>> log = get_logger(__name__)
    >>> log.info("training started")
    """
    global _LOGGER_CONFIGURED

    logger = logging.getLogger(name)
    if _LOGGER_CONFIGURED and logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    _LOGGER_CONFIGURED = True
    return logger


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and (if available) PyTorch RNGs.

    Parameters
    ----------
    seed:
        The integer seed shared across all RNG sources.

    Example
    -------
    >>> set_seed(42)
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        # torch is only required for the LSTM / MMoE paths
        pass


def ensure_directories() -> None:
    """Create artifact directories (models, checkpoints, plots, logs) if missing.

    Safe to call repeatedly; uses ``mkdir(parents=True, exist_ok=True)``.
    """
    for directory in (
        PATHS.saved_models_dir,
        PATHS.checkpoints_dir,
        PATHS.plots_dir,
        PATHS.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


@contextmanager
def timer(label: str, logger: Optional[logging.Logger] = None) -> Iterator[None]:
    """Context manager that logs how long a block of code runs.

    Parameters
    ----------
    label:
        Human-readable name for the timed block.
    logger:
        Optional logger. If omitted, messages go to the default ``payroll_ml``
        logger.

    Example
    -------
    >>> with timer("fit random forest"):
    ...     model.fit(X, y)
    """
    log = logger or get_logger()
    start = time.perf_counter()
    log.info("[START] %s", label)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        log.info("[DONE]  %s (%.2fs)", label, elapsed)


def get_torch_device():
    """Return the best available PyTorch device (cuda, mps, or cpu).

    Returns
    -------
    torch.device
        ``cuda`` when available, else Apple ``mps``, else ``cpu``.

    Example
    -------
    >>> device = get_torch_device()
    >>> model.to(device)
    """
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
