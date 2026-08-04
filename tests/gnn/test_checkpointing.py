import os
import tempfile
import time
from pathlib import Path
import torch
import torch.nn as nn
from src.gnn.checkpointing import (
    load_base_checkpoint_into_model,
    load_checkpoint_v2,
    resolve_resume_checkpoint,
    save_checkpoint_v2,
)


class SimpleBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(4, 4)
        self.age_head = nn.Linear(4, 1)


class SimpleE2Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(4, 4)
        self.age_head = nn.Linear(4, 1)
        self.go_readout = nn.Linear(4, 1)
        self.alpha = nn.Parameter(torch.tensor(1.0))


def test_schema_v2_save_and_load():
    model = SimpleE2Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "checkpoint.pt"
        save_checkpoint_v2(
            checkpoint_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            epoch=5,
            best_val=0.123,
            readout_mode="flat_plus_go_correction",
        )

        loaded = load_checkpoint_v2(ckpt_path)
        assert loaded["checkpoint_schema_version"] == 2
        assert loaded["epoch"] == 5
        assert loaded["best_val"] == 0.123
        assert loaded["readout_mode"] == "flat_plus_go_correction"


def test_schema_v2_multistage_metadata():
    model = SimpleE2Model()
    stages = [
        {"name": "phase_a", "epochs": 40, "active_components": ["go_readout", "alpha"], "lr_scale": 1.0},
        {
            "name": "phase_b",
            "epochs": 40,
            "active_components": ["flat_head", "go_readout", "alpha"],
            "lr_scale": 1.0,
            "component_lr_scales": {"go_readout": 1.0, "alpha": 1.0, "flat_head": 0.1},
        },
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "checkpoint_stage1.pt"
        save_checkpoint_v2(
            checkpoint_path=ckpt_path,
            model=model,
            epoch=45,
            best_val=0.089,
            readout_mode="flat_plus_go_correction",
            stages=stages,
            stage_index=1,
            stage_name="phase_b",
        )

        loaded = load_checkpoint_v2(ckpt_path)
        assert loaded["stage_index"] == 1
        assert loaded["stage_name"] == "phase_b"
        assert len(loaded["stages"]) == 2
        assert loaded["stages"][1]["component_lr_scales"] == {"go_readout": 1.0, "alpha": 1.0, "flat_head": 0.1}


def test_base_checkpoint_load_strict_backbone():
    base_model = SimpleBackbone()
    e2_model = SimpleE2Model()

    with tempfile.TemporaryDirectory() as tmpdir:
        base_path = Path(tmpdir) / "base.pt"
        save_checkpoint_v2(checkpoint_path=base_path, model=base_model, readout_mode="flat")

        # Loading base checkpoint into E2 model with strict_backbone
        ckpt_info = load_base_checkpoint_into_model(
            model=e2_model, base_checkpoint_path=base_path, mode="strict_backbone"
        )

        # Check that weights matched
        assert torch.allclose(e2_model.conv.weight, base_model.conv.weight)
        assert torch.allclose(e2_model.age_head.weight, base_model.age_head.weight)


def test_last_resume_file_selection():
    model = SimpleE2Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir)
        best_path = models_dir / "gnn_age_flat_plus_go_correction.pt"
        last_path = models_dir / "gnn_age_flat_plus_go_correction.last.pt"

        # Best global checkpoint saved at epoch 5
        save_checkpoint_v2(
            checkpoint_path=best_path,
            model=model,
            optimizer=optimizer,
            epoch=5,
            best_val=0.05,
            stage_index=0,
            stage_name="phase_a",
        )

        # Last checkpoint saved at epoch 12 (worse val MSE)
        save_checkpoint_v2(
            checkpoint_path=last_path,
            model=model,
            optimizer=optimizer,
            epoch=12,
            best_val=0.05,
            stage_index=0,
            stage_name="phase_a",
            extra_metadata={
                "stage_best_val": 0.065,
                "patience_counter": 3,
                "history": [{"epoch": 12, "val_mse": 0.07}],
            },
        )

        # Make best_path mtime NEWER than last_path to ensure last_path is preferred regardless of mtime
        os.utime(best_path, (time.time() + 10, time.time() + 10))

        resolved_path, loaded = resolve_resume_checkpoint(last_path, best_path)
        assert resolved_path == last_path
        assert loaded["epoch"] == 12
        assert loaded["stage_index"] == 0
        assert loaded["best_val"] == 0.05
        assert loaded["stage_best_val"] == 0.065
        assert loaded["patience_counter"] == 3
        assert loaded["history"][-1]["val_mse"] == 0.07


def test_resolve_resume_checkpoint_fallback():
    model = SimpleE2Model()

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir)
        best_path = models_dir / "gnn_age_flat.pt"
        last_path = models_dir / "gnn_age_flat.last.pt"

        save_checkpoint_v2(
            checkpoint_path=best_path,
            model=model,
            epoch=5,
            best_val=0.05,
        )

        # 1. Invalid last_path (missing 'epoch') -> fall back to best_path
        torch.save({"model_state_dict": model.state_dict()}, last_path)
        resolved_path, loaded = resolve_resume_checkpoint(last_path, best_path)
        assert resolved_path == best_path
        assert loaded["epoch"] == 5

        # 2. Corrupt last_path -> fall back to best_path
        with open(last_path, "w") as f:
            f.write("corrupted data")
        resolved_path, loaded = resolve_resume_checkpoint(last_path, best_path)
        assert resolved_path == best_path
        assert loaded["epoch"] == 5

        # 3. Missing last_path -> fall back to best_path
        last_path.unlink()
        resolved_path, loaded = resolve_resume_checkpoint(last_path, best_path)
        assert resolved_path == best_path
        assert loaded["epoch"] == 5


