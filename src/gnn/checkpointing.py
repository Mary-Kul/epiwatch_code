import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import nn

logger = logging.getLogger(__name__)


def compute_file_hash(file_path: Union[str, Path]) -> str:
    """Compute sha256 hash of a file."""
    file_path = Path(file_path)
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def filter_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Filter out static_ non-persistent buffer keys from state dict."""
    return {k: v for k, v in state_dict.items() if not k.startswith("static_")}


def save_checkpoint_v2(
    checkpoint_path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 1,
    best_val: float = float("inf"),
    readout_mode: str = "flat",
    catalog: Optional[Any] = None,
    base_checkpoint_path: Optional[Union[str, Path]] = None,
    base_checkpoint_hash: Optional[str] = None,
    stages: Optional[list] = None,
    stage_index: int = 0,
    stage_name: str = "single",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save model checkpoint with Schema V2 layout."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    state_dict = filter_state_dict(model.state_dict())

    catalog_type = getattr(catalog, "catalog_type", None) if catalog else None
    catalog_version = getattr(catalog, "catalog_version", None) if catalog else None
    catalog_hash = getattr(catalog, "catalog_hash", None) if catalog else None
    panel_hash = getattr(catalog, "panel_hash", None) if catalog else None

    if base_checkpoint_path and not base_checkpoint_hash:
        base_checkpoint_path = Path(base_checkpoint_path)
        if base_checkpoint_path.exists():
            base_checkpoint_hash = compute_file_hash(base_checkpoint_path)

    checkpoint = {
        "checkpoint_schema_version": 2,
        "model_state_dict": state_dict,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_val": best_val,
        "readout_mode": readout_mode,
        "catalog_type": catalog_type,
        "catalog_version": catalog_version,
        "catalog_hash": catalog_hash,
        "panel_hash": panel_hash,
        "base_checkpoint_path": str(base_checkpoint_path) if base_checkpoint_path else None,
        "base_checkpoint_hash": base_checkpoint_hash,
        "stages": stages or [],
        "stage_index": stage_index,
        "stage_name": stage_name,
        "selection_split": "val",
        "selection_frozen": False,
    }

    if extra_metadata:
        checkpoint.update(extra_metadata)

    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_checkpoint_v2(
    checkpoint_path: Union[str, Path], map_location: Union[str, torch.device] = "cpu"
) -> Dict[str, Any]:
    """Load a checkpoint (schema v1 or v2)."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint format in {checkpoint_path}")

    if "checkpoint_schema_version" not in checkpoint:
        checkpoint["checkpoint_schema_version"] = 1

    return checkpoint


def load_base_checkpoint_into_model(
    model: nn.Module,
    base_checkpoint_path: Union[str, Path],
    mode: str = "strict_backbone",
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """
    Load a base checkpoint (e.g. Exp11b gnn_age_flat.pt) into a target model (e.g. E2).
    In 'strict_backbone' mode:
    - Every key present in the base checkpoint MUST exist in the target model.
    - Missing keys in target model are strictly allowed ONLY for 'go_readout.*' and 'alpha'.
    """
    base_checkpoint_path = Path(base_checkpoint_path)
    checkpoint = load_checkpoint_v2(base_checkpoint_path, map_location=map_location)
    base_state_dict = filter_state_dict(checkpoint["model_state_dict"])

    target_state_dict = filter_state_dict(model.state_dict())

    if mode == "strict_backbone":
        base_keys = set(base_state_dict.keys())
        target_keys = set(target_state_dict.keys())

        # All base keys must be in target model
        missing_from_target = base_keys - target_keys
        if missing_from_target:
            raise KeyError(
                f"Base checkpoint has keys missing from target model: {missing_from_target}"
            )

        # Missing from base checkpoint must only be go_readout.* or alpha
        unloaded_in_target = target_keys - base_keys
        disallowed_unloaded = [
            k
            for k in unloaded_in_target
            if not (k.startswith("go_readout.") or k == "alpha")
        ]
        if disallowed_unloaded:
            raise KeyError(
                f"Target model has keys missing from base checkpoint that are not allowed: {disallowed_unloaded}"
            )

    # Load matching keys
    incompatible = model.load_state_dict(base_state_dict, strict=False)
    if mode == "strict_backbone":
        # Double check unexpected keys
        if incompatible.unexpected_keys:
            raise RuntimeError(f"Unexpected keys when loading base checkpoint: {incompatible.unexpected_keys}")

    return checkpoint


def resolve_resume_checkpoint(
    last_checkpoint_path: Optional[Union[str, Path]],
    checkpoint_path: Optional[Union[str, Path]],
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    """
    Resolve and load checkpoint for resume.

    Always prefers last_checkpoint_path when it exists and is a valid checkpoint (has model_state_dict + epoch),
    regardless of mtime vs best.pt.
    Falls back to checkpoint_path (best.pt) only if .last.pt is missing or invalid.
    Returns (resume_path, loaded_checkpoint_dict) or (None, None).
    """
    if last_checkpoint_path:
        last_path = Path(last_checkpoint_path)
        if last_path.exists():
            try:
                checkpoint = load_checkpoint_v2(last_path, map_location=map_location)
                if "epoch" in checkpoint:
                    return last_path, checkpoint
                else:
                    logger.warning("last_checkpoint_path %s is invalid (missing 'epoch')", last_path)
            except Exception as e:
                logger.warning("Failed to load last_checkpoint_path %s: %s", last_path, e)

    if checkpoint_path:
        best_path = Path(checkpoint_path)
        if best_path.exists():
            try:
                checkpoint = load_checkpoint_v2(best_path, map_location=map_location)
                return best_path, checkpoint
            except Exception as e:
                logger.warning("Failed to load checkpoint_path %s: %s", best_path, e)

    return None, None

