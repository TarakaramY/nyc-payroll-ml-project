"""Wide & Deep + Multi-gate Mixture of Experts (MMoE) model in PyTorch.

Purpose:
    Simplified implementation of the architecture in
    ``Final_Notebooks/WideDeep_MMoE_Training.ipynb``. The wide branch performs
    a linear memorization on raw features; the deep branch passes them through
    a shared MLP; a set of expert networks plus per-task gates produce
    task-specific representations fed into two classification towers.

Architecture
-----------
    Input features
        |-- Wide branch: Linear -> per-task logits
        |-- Deep branch: MLP -> shared representation
                         |-- Experts (K) -> expert_i outputs
                         |-- Gates_t (per task) -> softmax(K)
                         |-- Task tower_t: weighted-sum(experts) -> Linear -> logits
    Final logits per task = wide_logits_t + tower_logits_t
"""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch import nn

from ..config import FEATURE_COLUMNS, MMOE_CONFIG


class _MLP(nn.Module):
    """Simple configurable MLP with ReLU activations and dropout between layers."""

    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        self.net = nn.Sequential(*layers)
        self.out_dim = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WideDeepMMoE(nn.Module):
    """Wide & Deep + MMoE multi-task classifier.

    Parameters
    ----------
    num_features:
        Input feature dim. Defaults to the length of :data:`FEATURE_COLUMNS`.
    num_category_classes, num_overtime_classes:
        Per-task output dimensions.
    num_experts:
        Number of experts shared across tasks. Each task has its own gate.
    expert_hidden, tower_hidden:
        Hidden layer sizes for the expert and tower MLPs.
    wide_dropout, deep_dropout:
        Dropout rates for the wide and deep branches.

    Example
    -------
    >>> model = WideDeepMMoE()
    >>> logits_cat, logits_ot = model(torch.randn(16, 29))
    >>> logits_cat.shape
    torch.Size([16, 10])
    """

    def __init__(
        self,
        num_features: int = len(FEATURE_COLUMNS),
        num_category_classes: int = 10,
        num_overtime_classes: int = 4,
        num_experts: int = int(MMOE_CONFIG["num_experts"]),
        expert_hidden: List[int] = list(MMOE_CONFIG["expert_hidden"]),
        tower_hidden: List[int] = list(MMOE_CONFIG["tower_hidden"]),
        wide_dropout: float = float(MMOE_CONFIG["wide_dropout"]),
        deep_dropout: float = float(MMOE_CONFIG["deep_dropout"]),
    ) -> None:
        super().__init__()
        self.num_experts = num_experts

        # Wide branch: one linear head per task
        self.wide_category = nn.Sequential(
            nn.Dropout(wide_dropout), nn.Linear(num_features, num_category_classes)
        )
        self.wide_overtime = nn.Sequential(
            nn.Dropout(wide_dropout), nn.Linear(num_features, num_overtime_classes)
        )

        # Deep shared trunk
        self.shared_trunk = _MLP(num_features, expert_hidden, deep_dropout)
        trunk_out = self.shared_trunk.out_dim

        # K experts operating on the shared representation
        self.experts = nn.ModuleList(
            [_MLP(trunk_out, expert_hidden, deep_dropout) for _ in range(num_experts)]
        )
        expert_out = self.experts[0].out_dim

        # One gate per task; softmax over experts conditioned on shared rep
        self.gate_category = nn.Linear(trunk_out, num_experts)
        self.gate_overtime = nn.Linear(trunk_out, num_experts)

        # Task-specific towers
        self.tower_category = _MLP(expert_out, tower_hidden, deep_dropout)
        self.tower_overtime = _MLP(expert_out, tower_hidden, deep_dropout)

        self.category_head = nn.Linear(self.tower_category.out_dim, num_category_classes)
        self.overtime_head = nn.Linear(self.tower_overtime.out_dim, num_overtime_classes)

    def _combine_experts(
        self,
        expert_outputs: torch.Tensor,
        gate_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Weighted sum of expert outputs using softmax-normalized gates."""
        weights = torch.softmax(gate_logits, dim=-1).unsqueeze(-1)
        # expert_outputs: (batch, K, expert_out); weights: (batch, K, 1)
        return (expert_outputs * weights).sum(dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a forward pass returning both task logits.

        Parameters
        ----------
        x:
            Float tensor of shape ``(batch, num_features)``.

        Returns
        -------
        (category_logits, overtime_logits):
            Logit tensors for the two tasks.
        """
        wide_cat = self.wide_category(x)
        wide_ot = self.wide_overtime(x)

        shared = self.shared_trunk(x)
        experts = torch.stack([expert(shared) for expert in self.experts], dim=1)

        cat_combined = self._combine_experts(experts, self.gate_category(shared))
        ot_combined = self._combine_experts(experts, self.gate_overtime(shared))

        cat_logits = self.category_head(self.tower_category(cat_combined)) + wide_cat
        ot_logits = self.overtime_head(self.tower_overtime(ot_combined)) + wide_ot
        return cat_logits, ot_logits
