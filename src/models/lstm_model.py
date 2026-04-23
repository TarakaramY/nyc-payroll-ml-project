"""PyTorch Temporal LSTM for multi-task payroll prediction.

Purpose:
    Reproduce the architecture in ``Final_Notebooks/Temporal_LSTM_Training.ipynb``
    — a 2-layer LSTM that ingests sliding windows of 5 timesteps and emits
    logits for both the 10-class job category head and the 4-class overtime
    risk head.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from ..config import FEATURE_COLUMNS, LSTM_CONFIG


class PayrollSequenceDataset(Dataset):
    """PyTorch :class:`Dataset` wrapping pre-built (X, y_cat, y_ot) arrays.

    Parameters
    ----------
    X:
        Float32 array of shape ``(n_windows, sequence_length, n_features)``.
    y_category:
        Int64 array of job-category labels, length ``n_windows``.
    y_overtime:
        Int64 array of overtime-risk labels, length ``n_windows``.

    Example
    -------
    >>> ds = PayrollSequenceDataset(X_seq, y_cat, y_ot)
    >>> loader = DataLoader(ds, batch_size=2048, shuffle=True)
    """

    def __init__(
        self,
        X: np.ndarray,
        y_category: np.ndarray,
        y_overtime: np.ndarray,
    ) -> None:
        if not (len(X) == len(y_category) == len(y_overtime)):
            raise ValueError("X, y_category, y_overtime must have the same length")
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y_category = torch.as_tensor(y_category, dtype=torch.long)
        self.y_overtime = torch.as_tensor(y_overtime, dtype=torch.long)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y_category[idx], self.y_overtime[idx]


class TemporalMultiTaskLSTM(nn.Module):
    """Feature-projection -> stacked LSTM -> two task heads.

    The final hidden state is shared across both task heads, so the LSTM
    learns a temporal representation that is useful for both predictions.

    Parameters
    ----------
    num_features:
        Per-timestep feature dimensionality. Defaults to the length of
        :data:`FEATURE_COLUMNS`.
    projection_dim, hidden_size, num_layers, dropout:
        See :data:`config.LSTM_CONFIG`.
    num_category_classes, num_overtime_classes:
        Output dimensions for the two heads.

    Example
    -------
    >>> model = TemporalMultiTaskLSTM()
    >>> x = torch.randn(32, 5, 29)
    >>> cat_logits, ot_logits = model(x)
    >>> cat_logits.shape
    torch.Size([32, 10])
    """

    def __init__(
        self,
        num_features: int = len(FEATURE_COLUMNS),
        projection_dim: int = int(LSTM_CONFIG["projection_dim"]),
        hidden_size: int = int(LSTM_CONFIG["hidden_size"]),
        num_layers: int = int(LSTM_CONFIG["num_layers"]),
        dropout: float = float(LSTM_CONFIG["dropout"]),
        num_category_classes: int = 10,
        num_overtime_classes: int = 4,
    ) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(num_features, projection_dim),
            nn.BatchNorm1d(projection_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=projection_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.category_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_category_classes),
        )
        self.overtime_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_overtime_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a forward pass.

        Parameters
        ----------
        x:
            Float tensor of shape ``(batch, sequence_length, num_features)``.

        Returns
        -------
        (category_logits, overtime_logits):
            Logit tensors of shape ``(batch, num_category_classes)`` and
            ``(batch, num_overtime_classes)``.
        """
        batch, seq_len, feat = x.shape
        # BatchNorm1d expects (N, C) so flatten time into batch for projection
        projected = self.projection(x.reshape(batch * seq_len, feat))
        projected = projected.reshape(batch, seq_len, -1)

        _, (hidden, _) = self.lstm(projected)
        last_hidden = hidden[-1]  # (batch, hidden_size)

        return self.category_head(last_hidden), self.overtime_head(last_hidden)
