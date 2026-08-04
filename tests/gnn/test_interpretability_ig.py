import numpy as np
import pytest
import torch
import torch.nn as nn

from src.gnn.interpretability.integrated_gradients import (
    IntegratedGradients,
    get_quadrature_nodes_weights,
)


class DummyModelAdapter:
    """Mock model adapter for testing IG math."""

    def __init__(self, num_nodes=10):
        self.num_nodes = num_nodes
        self.device = torch.device("cpu")
        self.baseline_methylation = np.zeros(num_nodes, dtype=np.float32)

        # Simple linear MLP with skip connection
        self.w_gcn = torch.randn(num_nodes, dtype=torch.float32)
        self.w_skip = torch.randn(num_nodes, dtype=torch.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x[None, :]
        return np.dot(x, (self.w_gcn + self.w_skip).numpy()) + 5.0

    def get_gradients(self, x_interp: torch.Tensor):
        # f(x) = sum(x * (w_gcn + w_skip)) + 5.0
        # grad_full = w_gcn + w_skip
        # grad_skip = w_skip
        # grad_gcn = w_gcn
        batch_size = x_interp.size(0)
        grad_skip = self.w_skip.unsqueeze(0).repeat(batch_size, 1)
        grad_gcn = self.w_gcn.unsqueeze(0).repeat(batch_size, 1)
        grad_full = grad_skip + grad_gcn

        preds = (x_interp * (self.w_gcn + self.w_skip)).sum(dim=-1) + 5.0
        return preds, grad_full, grad_skip, grad_gcn


def test_quadrature_weights():
    alphas_gl, weights_gl = get_quadrature_nodes_weights(n_steps=20, method="gauss-legendre")
    assert len(alphas_gl) == 20
    assert np.isclose(np.sum(weights_gl), 1.0, atol=1e-5)

    alphas_r, weights_r = get_quadrature_nodes_weights(n_steps=20, method="riemann")
    assert len(alphas_r) == 21
    assert np.isclose(np.sum(weights_r), 1.0, atol=1e-5)


def test_integrated_gradients_completeness_and_linearity():
    adapter = DummyModelAdapter(num_nodes=10)
    ig = IntegratedGradients(adapter)

    x = np.random.randn(3, 10).astype(np.float32)
    baseline = np.zeros(10, dtype=np.float32)

    res = ig.attribute(x, baseline=baseline, n_steps=20, method="gauss-legendre")

    # 1. Linearity: attr_full == attr_skip + attr_gcn
    np.testing.assert_allclose(res.attr_full, res.attr_skip + res.attr_gcn, atol=1e-5)

    # 2. Completeness axiom: sum(attr_full) == f(x) - f(x_base)
    expected_diff = res.f_x - res.f_xbase
    sum_attr = res.attr_full.sum(axis=-1)
    np.testing.assert_allclose(sum_attr, expected_diff, atol=1e-4)
    np.testing.assert_allclose(res.delta, 0.0, atol=1e-4)
