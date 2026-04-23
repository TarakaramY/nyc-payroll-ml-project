"""Wide & Deep + PLE (Progressive Layered Extraction) multi-task model.

Purpose:
    Faithful port of the architecture in
    ``Final_Notebooks/WideDeep_MMoE_Training.ipynb``. Despite the filename
    saying "MMoE", the notebook's actual model is **Wide & Deep + PLE** — a
    more expressive design:

    - Wide branch:  DCN v2 CrossNetwork (explicit feature interactions)
                    followed by a linear projection to the shared dim.
    - Deep branch:  Gated-Residual-Network (GRN) stack with GLU.
    - Experts:      GRN-based experts, split into
                    * N_shared  shared experts
                    * N_task    task-specific experts *per task*
    - Gates:        One linear+softmax gate per task, with a temperature
                    knob for sharper routing.
    - Towers:       Residual GRN-stack towers ending in per-task Linear
                    heads.
    - Input:        BatchNorm1d + learnable feature-wise gate.

The class below matches ``WideDeepPLE`` from the notebook cell-for-cell.
The older ``WideDeepMMoE`` alias is retained for backwards compatibility —
it now simply wraps ``WideDeepPLE`` with the defaults from
:data:`config.MMOE_CONFIG`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from ..config import FEATURE_COLUMNS, MMOE_CONFIG


# ---------------------------------------------------------------------------
# Reusable blocks
# ---------------------------------------------------------------------------

class GatedResidualNetwork(nn.Module):
    """GRN block from Wen et al. 2019 (Temporal Fusion Transformer).

    ``Linear → GELU → Linear → GLU → residual → LayerNorm``. The GLU gate
    lets the network *suppress* useless features; the residual + LayerNorm
    make deep stacks trainable.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.skip = (
            nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        )
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim * 2)  # GLU splits this
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip(x)
        h = F.gelu(self.fc1(x))
        h = self.dropout(h)
        a, b = self.fc2(h).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)  # GLU
        return self.norm(h + skip)


class CrossNetwork(nn.Module):
    """DCN v2 cross network — explicit high-order feature interactions.

    ``x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l``. Far more expressive than a
    single linear for the Wide branch.
    """

    def __init__(self, input_dim: int, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(input_dim, input_dim) for _ in range(num_layers)]
        )

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for layer in self.layers:
            x = x0 * layer(x) + x
        return x


class ExpertGRN(nn.Module):
    """Thin wrapper around :class:`GatedResidualNetwork` used as a PLE expert."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.grn = GatedResidualNetwork(input_dim, hidden_dim, output_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.grn(x)


class PLEExtractionLayer(nn.Module):
    """One Progressive Layered Extraction layer with temperature-scaled gating.

    Each task has private experts *and* shares a pool of shared experts.
    Routing is a softmax gate conditioned on the task input, with a
    configurable temperature for sharper/softer routing.
    """

    def __init__(
        self,
        input_dim: int,
        expert_dim: int,
        num_shared: int,
        num_task: int,
        num_tasks: int,
        dropout: float,
        gate_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_tasks = num_tasks
        self.num_shared = num_shared
        self.num_task = num_task
        self.gate_temperature = gate_temperature
        total_experts = num_shared + num_task

        self.shared_experts = nn.ModuleList(
            [
                ExpertGRN(input_dim, expert_dim * 2, expert_dim, dropout)
                for _ in range(num_shared)
            ]
        )
        self.task_experts = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        ExpertGRN(input_dim, expert_dim * 2, expert_dim, dropout)
                        for _ in range(num_task)
                    ]
                )
                for _ in range(num_tasks)
            ]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(input_dim, total_experts) for _ in range(num_tasks)]
        )

    def forward(
        self, shared_input: torch.Tensor, task_inputs: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        shared_outs = [e(shared_input) for e in self.shared_experts]
        task_outputs: List[torch.Tensor] = []
        for t in range(self.num_tasks):
            private_outs = [e(task_inputs[t]) for e in self.task_experts[t]]
            all_outs = torch.stack(private_outs + shared_outs, dim=1)  # (B, total, d)
            logits = self.gates[t](task_inputs[t]) / self.gate_temperature
            gate_w = F.softmax(logits, dim=-1)
            mixed = torch.bmm(gate_w.unsqueeze(1), all_outs).squeeze(1)
            task_outputs.append(mixed)
        return task_outputs


class TaskTower(nn.Module):
    """Residual GRN-stack tower used per task."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.grn1 = GatedResidualNetwork(input_dim, hidden_dim, hidden_dim, dropout)
        self.grn2 = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim // 2, dropout)
        self.out = nn.Linear(hidden_dim // 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.grn1(x)
        h = self.grn2(h)
        return self.out(h)


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class WideDeepPLE(nn.Module):
    """Wide & Deep + Progressive Layered Extraction multi-task classifier.

    Parameters
    ----------
    input_dim:
        Feature dim. Defaults to the length of :data:`FEATURE_COLUMNS`.
    deep_layers:
        Hidden sizes for the deep GRN stack (default ``[512, 256, 128]``).
    cross_layers:
        Number of DCN v2 cross layers in the wide branch.
    num_shared_experts, num_task_experts, num_ple_layers:
        PLE hyperparameters.
    expert_hidden, tower_hidden:
        Expert / tower inner widths.
    num_category_classes, num_overtime_classes:
        Output dimensions.
    dropout, gate_temperature:
        Dropout rate and gate-softmax temperature.

    Example
    -------
    >>> model = WideDeepPLE()
    >>> logits_cat, logits_ot = model(torch.randn(16, 29))
    >>> logits_cat.shape
    torch.Size([16, 10])
    """

    def __init__(
        self,
        input_dim: int = len(FEATURE_COLUMNS),
        deep_layers: Optional[List[int]] = None,
        cross_layers: int = 3,
        num_shared_experts: int = 4,
        num_task_experts: int = 2,
        num_ple_layers: int = 2,
        expert_hidden: int = 192,
        tower_hidden: int = 192,
        num_category_classes: int = 10,
        num_overtime_classes: int = 4,
        dropout: float = 0.20,
        gate_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if deep_layers is None:
            deep_layers = [512, 256, 128]
        self.num_tasks = 2
        shared_dim = deep_layers[-1]

        # Input normalisation + learnable feature-wise gate
        self.input_bn = nn.BatchNorm1d(input_dim)
        self.input_gate = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid(),
        )

        # Wide branch: DCN v2 cross + projection
        self.cross = CrossNetwork(input_dim, cross_layers)
        self.wide_proj = nn.Linear(input_dim, shared_dim)

        # Deep branch: GRN stack
        deep_mods, prev = [], input_dim
        for dim in deep_layers:
            deep_mods.append(GatedResidualNetwork(prev, dim, dim, dropout))
            prev = dim
        self.deep = nn.Sequential(*deep_mods)

        combined_dim = shared_dim * 2

        # PLE extraction stack
        self.ple_layers = nn.ModuleList()
        in_dim = combined_dim
        for _ in range(num_ple_layers):
            self.ple_layers.append(
                PLEExtractionLayer(
                    input_dim=in_dim,
                    expert_dim=expert_hidden,
                    num_shared=num_shared_experts,
                    num_task=num_task_experts,
                    num_tasks=self.num_tasks,
                    dropout=dropout,
                    gate_temperature=gate_temperature,
                )
            )
            in_dim = expert_hidden

        # Per-task residual-GRN towers
        self.tower_category = TaskTower(expert_hidden, tower_hidden, num_category_classes, dropout)
        self.tower_overtime = TaskTower(expert_hidden, tower_hidden, num_overtime_classes, dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier init for 2D+ weights, zeros for biases."""
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a forward pass.

        Parameters
        ----------
        x:
            Float tensor of shape ``(batch, num_features)``.

        Returns
        -------
        (category_logits, overtime_logits):
            Logit tensors of shape ``(batch, num_category_classes)`` and
            ``(batch, num_overtime_classes)``.
        """
        x = self.input_bn(x)
        x = x * self.input_gate(x)

        wide_out = self.wide_proj(self.cross(x))
        deep_out = self.deep(x)
        combined = torch.cat([wide_out, deep_out], dim=-1)

        shared_input = combined
        task_inputs: List[torch.Tensor] = [combined, combined]
        for ple_layer in self.ple_layers:
            task_inputs = ple_layer(shared_input, task_inputs)
            shared_input = torch.stack(task_inputs, dim=0).mean(dim=0)

        return (
            self.tower_category(task_inputs[0]),
            self.tower_overtime(task_inputs[1]),
        )


# ---------------------------------------------------------------------------
# Backwards-compatible alias
# ---------------------------------------------------------------------------

class WideDeepMMoE(WideDeepPLE):
    """Backwards-compatible alias — PLE with defaults from ``MMOE_CONFIG``.

    Kept so ``from src.models import WideDeepMMoE`` continues to work.
    """

    def __init__(self, **overrides) -> None:
        expert_h = MMOE_CONFIG.get("expert_hidden", 192)
        if isinstance(expert_h, (list, tuple)):
            expert_h = int(expert_h[0])
        tower_h = MMOE_CONFIG.get("tower_hidden", 192)
        if isinstance(tower_h, (list, tuple)):
            tower_h = int(tower_h[0])
        cfg = {
            "num_shared_experts": int(MMOE_CONFIG.get("num_experts", 4)),
            "num_task_experts": 2,
            "num_ple_layers": 2,
            "expert_hidden": int(expert_h),
            "tower_hidden": int(tower_h),
            "dropout": float(MMOE_CONFIG.get("deep_dropout", 0.20)),
        }
        cfg.update(overrides)
        super().__init__(**cfg)
