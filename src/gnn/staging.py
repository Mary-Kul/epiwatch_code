from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional

import torch
from torch import nn


@dataclass
class TrainingStage:
    name: str
    epochs: int
    active_components: List[str]
    lr_scale: float = 1.0
    component_lr_scales: Optional[Dict[str, float]] = None


def parse_training_stages(stages_config: List[Dict[str, Any]]) -> List[TrainingStage]:
    """Parse list of stage dictionaries into TrainingStage objects."""
    stages = []
    for stage_dict in stages_config:
        stages.append(
            TrainingStage(
                name=stage_dict["name"],
                epochs=stage_dict["epochs"],
                active_components=list(stage_dict["active_components"]),
                lr_scale=float(stage_dict.get("lr_scale", 1.0)),
                component_lr_scales=stage_dict.get("component_lr_scales"),
            )
        )
    return stages


def get_component_parameters(model: nn.Module, component_name: str) -> List[nn.Parameter]:
    """Get list of parameters for a given named model component."""
    params = []
    if component_name == "encoder":
        for mod_name in ["sequence_gate", "sequence_projection", "conv", "node_head"]:
            if hasattr(model, mod_name):
                mod = getattr(model, mod_name)
                params.extend(mod.parameters())
    elif component_name == "flat_head":
        if hasattr(model, "age_head"):
            params.extend(model.age_head.parameters())
    elif component_name == "go_readout":
        if hasattr(model, "go_readout"):
            params.extend(model.go_readout.parameters())
    elif component_name == "alpha":
        if hasattr(model, "alpha") and isinstance(model.alpha, nn.Parameter):
            params.append(model.alpha)
    else:
        raise ValueError(f"Unknown component name: {component_name}")
    return params


def apply_training_stage(model: nn.Module, stage: TrainingStage) -> List[nn.Parameter]:
    """
    Freeze all parameters in model, then enable requires_grad=True
    only for named active components in stage.
    Returns list of trainable parameters.
    """
    # First, freeze ALL parameters
    for p in model.parameters():
        p.requires_grad = False

    active_params_set = set()
    for component in stage.active_components:
        comp_params = get_component_parameters(model, component)
        for p in comp_params:
            p.requires_grad = True
            active_params_set.add(p)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return trainable_params


def build_stage_optimizer(
    model: nn.Module,
    stage: TrainingStage,
    base_lr: float,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """Apply stage freezing and build Adam optimizer for active trainable parameters."""
    trainable_params = apply_training_stage(model, stage)
    if not trainable_params:
        raise ValueError(f"No trainable parameters found for stage '{stage.name}' with components {stage.active_components}")

    if stage.component_lr_scales:
        param_groups = []
        seen_params = set()
        for component in stage.active_components:
            comp_params = get_component_parameters(model, component)
            unique_comp_params = []
            for p in comp_params:
                if id(p) not in seen_params:
                    seen_params.add(id(p))
                    unique_comp_params.append(p)
            if unique_comp_params:
                scale = stage.component_lr_scales.get(component, stage.lr_scale)
                group_lr = base_lr * scale
                param_groups.append({"params": unique_comp_params, "lr": group_lr})
        return torch.optim.Adam(param_groups, weight_decay=weight_decay)
    else:
        lr = base_lr * stage.lr_scale
        return torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)


def check_stage_early_stop(
    val_loss: float,
    stage_best_val: float,
    patience_counter: int,
    patience_limit: int,
    lr_reduced: bool = False,
) -> tuple:
    """
    Evaluates stage-local early stopping based on stage_best_val.

    Returns:
        (new_stage_best_val, new_patience_counter, improved_stage, should_stop)
    """
    if val_loss < stage_best_val:
        return val_loss, 0, True, False

    new_patience = 0 if lr_reduced else patience_counter + 1
    should_stop = new_patience >= patience_limit
    return stage_best_val, new_patience, False, should_stop

