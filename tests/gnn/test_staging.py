import torch
import torch.nn as nn
from src.gnn.staging import (
    TrainingStage,
    apply_training_stage,
    build_stage_optimizer,
    check_stage_early_stop,
    parse_training_stages,
)


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.sequence_gate = nn.Linear(4, 1)
        self.sequence_projection = nn.Linear(4, 2)
        self.conv = nn.Linear(2, 8)
        self.node_head = nn.Linear(8, 1)
        self.age_head = nn.Linear(10, 1)
        self.go_readout = nn.Linear(10, 1)
        self.alpha = nn.Parameter(torch.tensor(1.0))


def test_stage_parsing_and_freezing():
    stages_config = [
        {"name": "stage1", "epochs": 10, "active_components": ["go_readout", "alpha"], "lr_scale": 1.0},
        {"name": "stage2", "epochs": 20, "active_components": ["encoder", "flat_head"], "lr_scale": 0.5},
    ]

    stages = parse_training_stages(stages_config)
    assert len(stages) == 2
    assert stages[0].name == "stage1"

    model = DummyModel()

    # Apply stage 1: only go_readout and alpha active
    trainable_1 = apply_training_stage(model, stages[0])
    active_param_names_1 = [
        name for name, p in model.named_parameters() if p.requires_grad
    ]
    assert "go_readout.weight" in active_param_names_1
    assert "go_readout.bias" in active_param_names_1
    assert "alpha" in active_param_names_1
    assert "age_head.weight" not in active_param_names_1
    assert "conv.weight" not in active_param_names_1

    # Apply stage 2: encoder and flat_head active
    optimizer_2 = build_stage_optimizer(model, stages[1], base_lr=1e-3)
    active_param_names_2 = [
        name for name, p in model.named_parameters() if p.requires_grad
    ]
    assert "age_head.weight" in active_param_names_2
    assert "conv.weight" in active_param_names_2
    assert "go_readout.weight" not in active_param_names_2
    assert optimizer_2.param_groups[0]["lr"] == 5e-4


def test_component_lr_scales():
    stages_config = [
        {
            "name": "phase_b",
            "epochs": 40,
            "active_components": ["flat_head", "go_readout", "alpha"],
            "lr_scale": 1.0,
            "component_lr_scales": {"go_readout": 1.0, "alpha": 1.0, "flat_head": 0.1},
        }
    ]

    stages = parse_training_stages(stages_config)
    assert len(stages) == 1
    assert stages[0].component_lr_scales == {"go_readout": 1.0, "alpha": 1.0, "flat_head": 0.1}

    model = DummyModel()
    base_lr = 1e-3
    optimizer = build_stage_optimizer(model, stages[0], base_lr=base_lr)

    # Should have 3 param groups: flat_head, go_readout, alpha
    assert len(optimizer.param_groups) == 3

    # Check flat_head group
    group_lrs = [group["lr"] for group in optimizer.param_groups]
    assert group_lrs == [1e-4, 1e-3, 1e-3]

    # Verify parameter deduplication: each param should be in exactly one group
    all_params_in_groups = []
    for group in optimizer.param_groups:
        all_params_in_groups.extend(group["params"])

    assert len(all_params_in_groups) == len(set(all_params_in_groups))
    # Active trainable params in DummyModel for flat_head (weight, bias), go_readout (weight, bias), alpha
    # age_head has weight & bias (2), go_readout has weight & bias (2), alpha (1) -> total 5 params
    assert len(all_params_in_groups) == 5


def test_check_stage_early_stop():
    # 1. Improvement vs stage best (even if val_loss is worse than global best)
    # Global best = 0.05, Stage 1 initial stage_best_val = inf
    new_best, patience, improved, stop = check_stage_early_stop(
        val_loss=0.08, stage_best_val=float("inf"), patience_counter=0, patience_limit=15
    )
    assert new_best == 0.08
    assert patience == 0
    assert improved is True
    assert not stop

    # Stage improves further from 0.08 to 0.07 (still > global best 0.05)
    new_best, patience, improved, stop = check_stage_early_stop(
        val_loss=0.07, stage_best_val=0.08, patience_counter=3, patience_limit=15
    )
    assert new_best == 0.07
    assert patience == 0
    assert improved is True
    assert not stop

    # 2. No improvement -> increments patience
    new_best, patience, improved, stop = check_stage_early_stop(
        val_loss=0.075, stage_best_val=0.07, patience_counter=2, patience_limit=15
    )
    assert new_best == 0.07
    assert patience == 3
    assert improved is False
    assert not stop

    # 3. LR reduced resets patience counter
    new_best, patience, improved, stop = check_stage_early_stop(
        val_loss=0.075, stage_best_val=0.07, patience_counter=10, patience_limit=15, lr_reduced=True
    )
    assert new_best == 0.07
    assert patience == 0
    assert improved is False
    assert not stop

    # 4. Reaching patience limit triggers early stop
    new_best, patience, improved, stop = check_stage_early_stop(
        val_loss=0.075, stage_best_val=0.07, patience_counter=14, patience_limit=15
    )
    assert new_best == 0.07
    assert patience == 15
    assert improved is False
    assert stop is True


def test_stage_early_stop_state_restoration():
    saved_stage_best_val = 0.065
    saved_patience_counter = 4

    # Mid-stage resume: first_epoch = 15 > stage_start_epoch = 1
    stage_start_epoch = 1
    first_epoch = 15
    if first_epoch > stage_start_epoch:
        stage_best_val = saved_stage_best_val if saved_stage_best_val is not None else float("inf")
        patience_counter = saved_patience_counter if saved_patience_counter is not None else 0
    else:
        stage_best_val = float("inf")
        patience_counter = 0

    assert stage_best_val == 0.065
    assert patience_counter == 4

    # Brand-new stage start: first_epoch = stage_start_epoch = 21
    stage_start_epoch = 21
    first_epoch = 21
    if first_epoch > stage_start_epoch:
        stage_best_val = saved_stage_best_val if saved_stage_best_val is not None else float("inf")
        patience_counter = saved_patience_counter if saved_patience_counter is not None else 0
    else:
        stage_best_val = float("inf")
        patience_counter = 0

    assert stage_best_val == float("inf")
    assert patience_counter == 0



