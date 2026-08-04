import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch


def compute_panel_hash(cpg_sites: List[str]) -> str:
    """Compute sha256 hash for panel CpG site names."""
    content = "\n".join(cpg_sites).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def compute_catalog_hash(
    catalog_type: str,
    catalog_version: str,
    expert_ids: List[str],
    membership_bool: np.ndarray,
    panel_hash: str,
) -> str:
    """Compute deterministic sha256 hash for an ExpertCatalog."""
    hasher = hashlib.sha256()
    hasher.update(f"{catalog_type}:{catalog_version}:{panel_hash}\n".encode("utf-8"))
    hasher.update(",".join(expert_ids).encode("utf-8"))
    hasher.update(np.ascontiguousarray(membership_bool).tobytes())
    return hasher.hexdigest()


@dataclass
class ExpertCatalog:
    catalog_type: str
    schema_version: int
    catalog_version: str
    catalog_hash: str
    panel_hash: str
    expert_ids: List[str]
    expert_names: List[str]
    membership: torch.Tensor  # Bool[T, N]
    mean_membership: torch.Tensor  # Float[T, N]
    covered_mask: torch.Tensor  # Bool[N]
    unassigned_indices: torch.Tensor  # Long[U]
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        # Validate invariants
        T, N = self.membership.shape
        if self.mean_membership.shape != (T, N):
            raise ValueError(
                f"mean_membership shape {self.mean_membership.shape} mismatch with membership shape ({T}, {N})"
            )
        if len(self.expert_ids) != T or len(self.expert_names) != T:
            raise ValueError(
                f"expert_ids length ({len(self.expert_ids)}) or expert_names length ({len(self.expert_names)}) mismatch with T={T}"
            )
        if "unassigned" in [name.lower() for name in self.expert_names]:
            raise ValueError("New catalogs must NOT contain an 'unassigned' expert row.")

        # Covered & unassigned partition
        if self.covered_mask.shape[0] != N:
            raise ValueError(f"covered_mask length ({self.covered_mask.shape[0]}) mismatch with N={N}")

        U = len(self.unassigned_indices)
        num_covered = int(self.covered_mask.sum().item())
        if num_covered + U != N:
            raise ValueError(
                f"Covered ({num_covered}) + Unassigned ({U}) does not equal total CpGs ({N})"
            )

        # Check mean_membership row sums
        if T > 0:
            row_sums = self.mean_membership.sum(dim=1)
            if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5):
                raise ValueError("All rows of mean_membership must sum to 1.0")

    def to(self, device: torch.device) -> "ExpertCatalog":
        """Move catalog tensors to specified PyTorch device."""
        return ExpertCatalog(
            catalog_type=self.catalog_type,
            schema_version=self.schema_version,
            catalog_version=self.catalog_version,
            catalog_hash=self.catalog_hash,
            panel_hash=self.panel_hash,
            expert_ids=self.expert_ids,
            expert_names=self.expert_names,
            membership=self.membership.to(device),
            mean_membership=self.mean_membership.to(device),
            covered_mask=self.covered_mask.to(device),
            unassigned_indices=self.unassigned_indices.to(device),
            metadata=self.metadata,
        )

    @property
    def num_experts(self) -> int:
        return len(self.expert_ids)

    @property
    def num_cpgs(self) -> int:
        return self.membership.shape[1]

    @property
    def num_unassigned(self) -> int:
        return len(self.unassigned_indices)


def create_expert_catalog(
    catalog_type: str,
    catalog_version: str,
    cpg_sites: List[str],
    expert_ids: List[str],
    expert_names: List[str],
    membership_bool: np.ndarray,  # [T, N] bool
    metadata: Optional[Dict] = None,
) -> ExpertCatalog:
    """Factory function to build an ExpertCatalog from raw arrays."""
    T, N = membership_bool.shape
    if N != len(cpg_sites):
        raise ValueError(f"Membership matrix N ({N}) does not match CpG sites count ({len(cpg_sites)})")

    panel_hash = compute_panel_hash(cpg_sites)
    catalog_hash = compute_catalog_hash(
        catalog_type, catalog_version, expert_ids, membership_bool, panel_hash
    )

    # Compute mean_membership (row-normalized)
    row_sums = membership_bool.sum(axis=1, keepdims=True).astype(np.float32)
    mean_membership_np = np.divide(
        membership_bool.astype(np.float32),
        row_sums,
        out=np.zeros((T, N), dtype=np.float32),
        where=row_sums != 0,
    )

    # Covered mask and unassigned indices
    covered_mask_np = membership_bool.sum(axis=0) > 0
    unassigned_indices_np = np.where(~covered_mask_np)[0].astype(np.int64)

    return ExpertCatalog(
        catalog_type=catalog_type,
        schema_version=1,
        catalog_version=catalog_version,
        catalog_hash=catalog_hash,
        panel_hash=panel_hash,
        expert_ids=list(expert_ids),
        expert_names=list(expert_names),
        membership=torch.from_numpy(membership_bool.astype(bool)),
        mean_membership=torch.from_numpy(mean_membership_np),
        covered_mask=torch.from_numpy(covered_mask_np),
        unassigned_indices=torch.from_numpy(unassigned_indices_np),
        metadata=metadata or {},
    )


def save_expert_catalog(catalog: ExpertCatalog, catalog_dir: Union[str, Path]) -> Path:
    """Save an ExpertCatalog to a directory with manifest, membership.npz, experts.json, audit.json."""
    catalog_dir = Path(catalog_dir)
    catalog_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "catalog_type": catalog.catalog_type,
        "schema_version": catalog.schema_version,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": catalog.catalog_hash,
        "panel_hash": catalog.panel_hash,
        "num_experts": catalog.num_experts,
        "num_cpgs": catalog.num_cpgs,
        "num_unassigned": catalog.num_unassigned,
        "metadata": catalog.metadata,
    }
    with open(catalog_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    np.savez_compressed(
        catalog_dir / "membership.npz",
        membership=catalog.membership.cpu().numpy(),
        mean_membership=catalog.mean_membership.cpu().numpy(),
        covered_mask=catalog.covered_mask.cpu().numpy(),
        unassigned_indices=catalog.unassigned_indices.cpu().numpy(),
    )

    experts = []
    for i in range(catalog.num_experts):
        experts.append(
            {
                "expert_id": catalog.expert_ids[i],
                "expert_name": catalog.expert_names[i],
                "num_cpgs": int(catalog.membership[i].sum().item()),
            }
        )
    with open(catalog_dir / "experts.json", "w") as f:
        json.dump(experts, f, indent=2)

    audit = catalog.metadata.get("audit", {})
    with open(catalog_dir / "audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    return catalog_dir


def load_expert_catalog(
    catalog_dir: Union[str, Path], cpg_sites: Optional[List[str]] = None
) -> ExpertCatalog:
    """Load and validate an ExpertCatalog from disk."""
    catalog_dir = Path(catalog_dir)
    manifest_path = catalog_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found in catalog dir: {manifest_path}")

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported catalog schema version: {manifest.get('schema_version')}")

    if cpg_sites is not None:
        expected_panel_hash = compute_panel_hash(cpg_sites)
        if manifest["panel_hash"] != expected_panel_hash:
            raise ValueError(
                f"Panel hash mismatch! Expected {expected_panel_hash}, catalog has {manifest['panel_hash']}"
            )

    membership_data = np.load(catalog_dir / "membership.npz")
    membership_bool = membership_data["membership"].astype(bool)
    mean_membership = membership_data["mean_membership"].astype(np.float32)
    covered_mask = membership_data["covered_mask"].astype(bool)
    unassigned_indices = membership_data["unassigned_indices"].astype(np.int64)

    with open(catalog_dir / "experts.json", "r") as f:
        experts_info = json.load(f)

    expert_ids = [exp.get("expert_id", exp.get("go_id")) for exp in experts_info]
    expert_names = [exp.get("expert_name", exp.get("name")) for exp in experts_info]

    # Re-verify hash
    computed_hash = compute_catalog_hash(
        manifest["catalog_type"],
        manifest["catalog_version"],
        expert_ids,
        membership_bool,
        manifest["panel_hash"],
    )
    if computed_hash != manifest["catalog_hash"]:
        raise ValueError(f"Catalog hash mismatch! Manifest: {manifest['catalog_hash']}, computed: {computed_hash}")

    audit = {}
    audit_path = catalog_dir / "audit.json"
    if audit_path.exists():
        with open(audit_path, "r") as f:
            audit = json.load(f)

    metadata = manifest.get("metadata", {})
    metadata["audit"] = audit

    return ExpertCatalog(
        catalog_type=manifest["catalog_type"],
        schema_version=manifest["schema_version"],
        catalog_version=manifest["catalog_version"],
        catalog_hash=manifest["catalog_hash"],
        panel_hash=manifest["panel_hash"],
        expert_ids=expert_ids,
        expert_names=expert_names,
        membership=torch.from_numpy(membership_bool),
        mean_membership=torch.from_numpy(mean_membership),
        covered_mask=torch.from_numpy(covered_mask),
        unassigned_indices=torch.from_numpy(unassigned_indices),
        metadata=metadata,
    )
