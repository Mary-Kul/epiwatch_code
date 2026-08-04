from pathlib import Path
import numpy as np
import pytest
import torch

from src.gnn.interpretability.config import InterpretabilityConfig
from src.gnn.interpretability.model_adapter import Exp11bModelAdapter, compute_sha256


def test_model_adapter_loading_and_integrity():
    exp_dir = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/experiments/_frozen_current_best_exp11b")
    if not (exp_dir / "models" / "gnn_age_flat.pt").exists():
        pytest.skip("Frozen Exp11b checkpoint not found.")

    config = InterpretabilityConfig(experiment_dir=exp_dir, device="cpu")

    ckpt_path = exp_dir / "models" / "gnn_age_flat.pt"
    hash_before = compute_sha256(ckpt_path)

    adapter = Exp11bModelAdapter(config)

    hash_after = compute_sha256(ckpt_path)
    assert hash_before == hash_after
    assert adapter.verify_checkpoint_integrity()

    # Test predict
    dummy_x = np.random.randn(2, 3833).astype(np.float32)
    preds = adapter.predict(dummy_x)
    assert preds.shape == (2,)

    # Test gradients
    x_tensor = torch.as_tensor(dummy_x, dtype=torch.float32, device=adapter.device).requires_grad_(True)
    p, g_full, g_skip, g_gcn = adapter.get_gradients(x_tensor)
    assert p.shape == (2,)
    assert g_full.shape == (2, 3833)
    assert g_skip.shape == (2, 3833)
    assert g_gcn.shape == (2, 3833)
