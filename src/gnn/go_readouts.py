from typing import Optional, Union

import torch
from torch import nn

from src.gnn.catalogs import ExpertCatalog


def pool_expert_features(
    cpg_scores: torch.Tensor,
    membership: torch.Tensor,
    mean_membership: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Pool CpG scores into expert features [mean, max, min].
    cpg_scores: [B, N]
    membership: [T, N] (bool or float > 0)
    mean_membership: [T, N] (float, rows sum to 1.0)
    Returns: features [B, T, 3]
    """
    batch_size = cpg_scores.size(0)
    num_experts = membership.size(0)

    # 1. Means
    if mean_membership is not None:
        means = torch.matmul(cpg_scores, mean_membership.t())
    else:
        # Fallback if mean_membership not precomputed
        m_float = membership.to(dtype=cpg_scores.dtype)
        sums = m_float.sum(dim=1, keepdim=True).clamp_min(1.0)
        norm_m = m_float / sums
        means = torch.matmul(cpg_scores, norm_m.t())

    # 2. Maxs & Mins
    maxs = []
    mins = []
    membership_bool = membership if membership.dtype == torch.bool else (membership > 0)
    for t in range(num_experts):
        mask = membership_bool[t]
        if mask.any():
            expert_scores = cpg_scores[:, mask]  # [B, n_t]
            maxs.append(expert_scores.max(dim=1)[0])
            mins.append(expert_scores.min(dim=1)[0])
        else:
            maxs.append(torch.zeros(batch_size, device=cpg_scores.device, dtype=cpg_scores.dtype))
            mins.append(torch.zeros(batch_size, device=cpg_scores.device, dtype=cpg_scores.dtype))

    maxs_tensor = torch.stack(maxs, dim=1)
    mins_tensor = torch.stack(mins, dim=1)

    # Features: [B, T, 3]
    return torch.stack([means, maxs_tensor, mins_tensor], dim=2)


class GoGatedReadout(nn.Module):
    """
    Legacy GO-gated readout bottleneck.
    Pools CpG scores by expert groups [mean, max, min] and applies gated fusion.
    Used for legacy go_expert pooling mode with aggregated unassigned row.
    """

    def __init__(self, num_experts: int):
        super().__init__()
        self.num_experts = num_experts

        self.contrib_layer = nn.Conv1d(
            num_experts * 3, num_experts, kernel_size=1, groups=num_experts
        )
        self.gate_layer = nn.Conv1d(
            num_experts * 3, num_experts, kernel_size=1, groups=num_experts
        )

        self.global_bias = nn.Parameter(torch.tensor(47.5))

        nn.init.normal_(self.contrib_layer.weight, std=0.02)
        nn.init.constant_(self.contrib_layer.bias, 0.0)
        nn.init.normal_(self.gate_layer.weight, std=0.02)
        nn.init.constant_(self.gate_layer.bias, 0.0)

    def forward(
        self, cpg_scores: torch.Tensor, membership_matrix: torch.Tensor
    ) -> torch.Tensor:
        """
        cpg_scores: [B, N]
        membership_matrix: [T, N]
        """
        batch_size = cpg_scores.size(0)
        features = pool_expert_features(cpg_scores, membership_matrix)

        x = features.view(batch_size, self.num_experts * 3, 1)

        self.contributions = self.contrib_layer(x).squeeze(2)  # [B, T]
        self.gates = torch.sigmoid(self.gate_layer(x).squeeze(2))  # [B, T]

        expert_outputs = self.gates * self.contributions
        age = self.global_bias + expert_outputs.sum(dim=1)

        return age


class GoLinearSkipReadout(nn.Module):
    """
    E1: GO Linear Skip Readout.
    Real T experts process covered CpGs.
    Unassigned CpGs pass through a direct linear skip connection (bias=False).
    age = bias + sum(gate * contrib) + Linear(U, 1, bias=False)(S[:, U])
    """

    def __init__(
        self,
        num_experts: int,
        unassigned_indices: Union[torch.Tensor, int],
        global_bias: float = 47.5,
    ):
        super().__init__()
        self.num_experts = num_experts

        if isinstance(unassigned_indices, torch.Tensor):
            self.register_buffer(
                "unassigned_indices", unassigned_indices.to(dtype=torch.long), persistent=False
            )
            num_unassigned = len(unassigned_indices)
        else:
            self.unassigned_indices = None
            num_unassigned = int(unassigned_indices)

        self.num_unassigned = num_unassigned

        self.contrib_layer = nn.Conv1d(
            num_experts * 3, num_experts, kernel_size=1, groups=num_experts
        )
        self.gate_layer = nn.Conv1d(
            num_experts * 3, num_experts, kernel_size=1, groups=num_experts
        )

        if num_unassigned > 0:
            self.skip_linear = nn.Linear(num_unassigned, 1, bias=False)
            nn.init.normal_(self.skip_linear.weight, std=0.02)
        else:
            self.skip_linear = None

        self.global_bias = nn.Parameter(torch.tensor(float(global_bias)))

        nn.init.normal_(self.contrib_layer.weight, std=0.02)
        nn.init.constant_(self.contrib_layer.bias, 0.0)
        nn.init.normal_(self.gate_layer.weight, std=0.02)
        nn.init.constant_(self.gate_layer.bias, 0.0)

    def forward(
        self,
        cpg_scores: torch.Tensor,
        catalog_or_membership: Union[ExpertCatalog, torch.Tensor],
        unassigned_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = cpg_scores.size(0)

        if isinstance(catalog_or_membership, ExpertCatalog):
            membership = catalog_or_membership.membership
            mean_membership = catalog_or_membership.mean_membership
            u_indices = catalog_or_membership.unassigned_indices
        else:
            membership = catalog_or_membership
            mean_membership = None
            u_indices = (
                unassigned_indices
                if unassigned_indices is not None
                else getattr(self, "unassigned_indices", None)
            )

        features = pool_expert_features(cpg_scores, membership, mean_membership)
        x = features.view(batch_size, self.num_experts * 3, 1)

        contributions = self.contrib_layer(x).squeeze(2)  # [B, T]
        gates = torch.sigmoid(self.gate_layer(x).squeeze(2))  # [B, T]

        expert_outputs = gates * contributions
        age = self.global_bias + expert_outputs.sum(dim=1)

        if self.skip_linear is not None and u_indices is not None and len(u_indices) > 0:
            unassigned_scores = cpg_scores[:, u_indices]
            skip_contrib = self.skip_linear(unassigned_scores).squeeze(-1)
            age = age + skip_contrib

        return age


class GoCorrectionReadout(nn.Module):
    """
    E2: GO Correction Readout.
    Zero-initialized contrib_layer so initial correction is EXACTLY 0.0 but trainable.
    age = flat_age + alpha * correction
    """

    def __init__(self, num_experts: int):
        super().__init__()
        self.num_experts = num_experts

        self.contrib_layer = nn.Conv1d(
            num_experts * 3, num_experts, kernel_size=1, groups=num_experts
        )
        self.gate_layer = nn.Conv1d(
            num_experts * 3, num_experts, kernel_size=1, groups=num_experts
        )

        # Zero init contrib so initial correction output is 0.0
        nn.init.zeros_(self.contrib_layer.weight)
        nn.init.zeros_(self.contrib_layer.bias)
        nn.init.normal_(self.gate_layer.weight, std=0.02)
        nn.init.constant_(self.gate_layer.bias, 0.0)

    def forward(
        self,
        cpg_scores: torch.Tensor,
        catalog_or_membership: Union[ExpertCatalog, torch.Tensor],
    ) -> torch.Tensor:
        batch_size = cpg_scores.size(0)

        if isinstance(catalog_or_membership, ExpertCatalog):
            membership = catalog_or_membership.membership
            mean_membership = catalog_or_membership.mean_membership
        else:
            membership = catalog_or_membership
            mean_membership = None

        features = pool_expert_features(cpg_scores, membership, mean_membership)
        x = features.view(batch_size, self.num_experts * 3, 1)

        contributions = self.contrib_layer(x).squeeze(2)  # [B, T]
        gates = torch.sigmoid(self.gate_layer(x).squeeze(2))  # [B, T]

        correction = (gates * contributions).sum(dim=1)  # [B]
        return correction
