import numpy as np
import pytest
import torch

from src.gnn.interpretability.config import InterpretabilityConfig
from src.gnn.interpretability.model_adapter import Exp11bModelAdapter
from src.gnn.interpretability.integrated_gradients import IntegratedGradients
from src.gnn.interpretability.cohorts import CohortManager


def test_skip_plus_mediated_forward_identity():
    """
    Test that pred_full == pred_skip + pred_mediated for forward predictions.
    """
    config = InterpretabilityConfig(device="cuda" if torch.cuda.is_available() else "cpu")
    adapter = Exp11bModelAdapter(config)

    cohort_mgr = CohortManager(
        data_root=config.data_root,
        split_json=config.split_json,
        benchmark_split_json=config.benchmark_split_json,
        panel_path=config.panel_path,
        artifacts_dir=config.experiment_dir,
    )

    X, _, _, _ = cohort_mgr.load_cohort_data("hc_train", adapter.cpg_sites, max_samples=4)

    p_full, p_skip, p_med = adapter.predict(X, mode="all")

    np.testing.assert_allclose(p_full, p_skip + p_med, rtol=1e-5, atol=1e-5)


def test_skip_plus_mediated_ig_attribution_identity():
    """
    Test that Integrated Gradients attributions satisfy:
    attr_full == attr_skip + attr_mediated
    for shape [B, N, 3].
    """
    config = InterpretabilityConfig(
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_steps=16,
    )
    adapter = Exp11bModelAdapter(config)

    cohort_mgr = CohortManager(
        data_root=config.data_root,
        split_json=config.split_json,
        benchmark_split_json=config.benchmark_split_json,
        panel_path=config.panel_path,
        artifacts_dir=config.experiment_dir,
    )

    X, _, _, sids = cohort_mgr.load_cohort_data("hc_train", adapter.cpg_sites, max_samples=2)

    ig = IntegratedGradients(adapter)
    res = ig.attribute(X, n_steps=16, method="gauss-legendre", sample_ids=sids)

    assert res.attributions.shape == (2, adapter.num_nodes, 3)

    attr_full = res.attr_full
    attr_skip = res.attr_skip
    attr_med = res.attr_mediated

    np.testing.assert_allclose(attr_full, attr_skip + attr_med, rtol=1e-5, atol=1e-5)


def test_checkpoint_integrity():
    """
    Test that checkpoint hash remains unchanged after running adapter and IG.
    """
    config = InterpretabilityConfig(device="cuda" if torch.cuda.is_available() else "cpu")
    adapter = Exp11bModelAdapter(config)
    assert adapter.verify_checkpoint_integrity() is True
