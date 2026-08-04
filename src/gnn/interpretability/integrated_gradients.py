from dataclasses import dataclass
import logging
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from src.gnn.interpretability.model_adapter import Exp11bModelAdapter

logger = logging.getLogger(__name__)


@dataclass
class AttributionResult:
    attributions: np.ndarray  # [B, N, 3] where 0=full, 1=skip, 2=mediated
    delta: np.ndarray         # [B, 3] or [B] completeness delta
    f_x: np.ndarray           # [B, 3] or [B]
    f_xbase: np.ndarray       # [B, 3] or [B]
    sample_ids: Optional[List[str]] = None

    def __post_init__(self):
        self.attributions = np.asarray(self.attributions, dtype=np.float32)
        if self.attributions.ndim == 2:
            # If loaded from legacy [B, N] full array, reshape or expand
            B, N = self.attributions.shape
            zeros = np.zeros((B, N), dtype=np.float32)
            self.attributions = np.stack([self.attributions, zeros, zeros], axis=-1)

        self.delta = np.asarray(self.delta, dtype=np.float32)
        self.f_x = np.asarray(self.f_x, dtype=np.float32)
        self.f_xbase = np.asarray(self.f_xbase, dtype=np.float32)

    @property
    def attr_full(self) -> np.ndarray:
        return self.attributions[:, :, 0]

    @property
    def attr_skip(self) -> np.ndarray:
        return self.attributions[:, :, 1]

    @property
    def attr_mediated(self) -> np.ndarray:
        return self.attributions[:, :, 2]

    @property
    def attr_gcn(self) -> np.ndarray:
        return self.attributions[:, :, 2]


def get_quadrature_nodes_weights(
    n_steps: int = 32, method: str = "gauss-legendre"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (alphas, weights) where sum(weights) == 1.0.
    """
    if method == "gauss-legendre":
        nodes, weights = np.polynomial.legendre.leggauss(n_steps)
        alphas = 0.5 * (nodes + 1.0)
        weights = 0.5 * weights
        return alphas.astype(np.float32), weights.astype(np.float32)
    elif method == "riemann":
        alphas = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float32)
        step = 1.0 / n_steps
        weights = np.full(n_steps + 1, step, dtype=np.float32)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        return alphas, weights
    else:
        raise ValueError(f"Unknown integration method: {method}")


class IntegratedGradients:
    """
    Computes Integrated Gradients for methylation input with full/skip/mediated path decomposition.
    Returns attributions as [B, N, 3] where index 0=full, 1=skip, 2=mediated.
    """

    def __init__(self, model_adapter: Exp11bModelAdapter):
        self.adapter = model_adapter
        self.device = model_adapter.device
        self.num_nodes = model_adapter.num_nodes

    def attribute(
        self,
        x: np.ndarray,
        baseline: Optional[np.ndarray] = None,
        n_steps: int = 32,
        method: str = "gauss-legendre",
        sample_ids: Optional[List[str]] = None,
        chunk_size: int = 16,
    ) -> AttributionResult:
        """
        x: numpy array of shape [B, N] or [N]
        baseline: optional numpy array of shape [N] or [1, N]
        Returns:
            AttributionResult containing attributions array of shape [B, N, 3] for full/skip/mediated
        """
        if x.ndim == 1:
            x = x[None, :]
        batch_size, N = x.shape
        assert N == self.num_nodes, f"Expected {self.num_nodes} CpGs, got {N}"

        if baseline is None:
            baseline = self.adapter.baseline_methylation
        if baseline.ndim == 1:
            baseline = baseline[None, :]

        if batch_size > chunk_size:
            return self._attribute_batched(
                x, baseline, n_steps, method, sample_ids, chunk_size
            )

        alphas, weights = get_quadrature_nodes_weights(n_steps=n_steps, method=method)

        # Precompute endpoint predictions for full, skip, mediated
        fx_full, fx_skip, fx_med = self.adapter.predict(x, mode="all")
        fx0_full, fx0_skip, fx0_med = self.adapter.predict(np.repeat(baseline, batch_size, axis=0), mode="all")

        f_x = np.column_stack([fx_full, fx_skip, fx_med])
        f_xbase = np.column_stack([fx0_full, fx0_skip, fx0_med])

        diff = x - baseline  # [B, N]
        diff_tensor = torch.as_tensor(diff, dtype=torch.float32, device=self.device)
        baseline_tensor = torch.as_tensor(baseline, dtype=torch.float32, device=self.device)

        accum_full = torch.zeros((batch_size, N), dtype=torch.float32, device=self.device)
        accum_skip = torch.zeros((batch_size, N), dtype=torch.float32, device=self.device)
        accum_med = torch.zeros((batch_size, N), dtype=torch.float32, device=self.device)

        for alpha, w in zip(alphas, weights):
            x_step = baseline_tensor + float(alpha) * diff_tensor
            x_step = x_step.detach().requires_grad_(True)

            _, (grad_full, grad_skip, grad_med) = self.adapter.get_decomposed_gradients(x_step)

            accum_full += float(w) * grad_full.detach()
            accum_skip += float(w) * grad_skip.detach()
            accum_med += float(w) * grad_med.detach()

        attr_full = (diff_tensor * accum_full).cpu().numpy()
        attr_skip = (diff_tensor * accum_skip).cpu().numpy()
        attr_med = (diff_tensor * accum_med).cpu().numpy()

        attributions = np.stack([attr_full, attr_skip, attr_med], axis=-1)  # [B, N, 3]

        sum_full = attr_full.sum(axis=-1)
        sum_skip = attr_skip.sum(axis=-1)
        sum_med = attr_med.sum(axis=-1)

        delta_full = (fx_full - fx0_full) - sum_full
        delta_skip = (fx_skip - fx0_skip) - sum_skip
        delta_med = (fx_med - fx0_med) - sum_med

        delta = np.column_stack([delta_full, delta_skip, delta_med])

        return AttributionResult(
            attributions=attributions,
            delta=delta,
            f_x=f_x,
            f_xbase=f_xbase,
            sample_ids=sample_ids,
        )

    def _attribute_batched(
        self,
        x: np.ndarray,
        baseline: np.ndarray,
        n_steps: int,
        method: str,
        sample_ids: Optional[List[str]],
        chunk_size: int,
    ) -> AttributionResult:
        batch_size = x.shape[0]
        results = []

        for start_idx in range(0, batch_size, chunk_size):
            end_idx = min(start_idx + chunk_size, batch_size)
            sub_x = x[start_idx:end_idx]
            sub_ids = sample_ids[start_idx:end_idx] if sample_ids else None

            res = self.attribute(
                sub_x,
                baseline=baseline,
                n_steps=n_steps,
                method=method,
                sample_ids=sub_ids,
                chunk_size=chunk_size,
            )
            results.append(res)

        attributions = np.concatenate([r.attributions for r in results], axis=0)
        delta = np.concatenate([r.delta for r in results], axis=0)
        f_x = np.concatenate([r.f_x for r in results], axis=0)
        f_xbase = np.concatenate([r.f_xbase for r in results], axis=0)
        combined_ids = [] if sample_ids else None
        if sample_ids:
            for r in results:
                if r.sample_ids:
                    combined_ids.extend(r.sample_ids)

        return AttributionResult(
            attributions=attributions,
            delta=delta,
            f_x=f_x,
            f_xbase=f_xbase,
            sample_ids=combined_ids,
        )
