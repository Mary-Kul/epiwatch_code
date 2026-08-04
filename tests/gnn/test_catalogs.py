import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch

from src.gnn.catalogs import (
    ExpertCatalog,
    compute_catalog_hash,
    compute_panel_hash,
    create_expert_catalog,
    load_expert_catalog,
    save_expert_catalog,
)


def test_catalog_invariants_and_hashing():
    cpg_sites = ["cg001", "cg002", "cg003", "cg004", "cg005"]
    expert_ids = ["GO:001", "GO:002"]
    expert_names = ["process_1", "process_2"]

    # CpG 0, 1, 2 covered by GO:001; CpG 2, 3 covered by GO:002; CpG 4 is unassigned
    membership_bool = np.array(
        [[True, True, True, False, False], [False, False, True, True, False]], dtype=bool
    )

    catalog = create_expert_catalog(
        catalog_type="go_biological_process",
        catalog_version="v1",
        cpg_sites=cpg_sites,
        expert_ids=expert_ids,
        expert_names=expert_names,
        membership_bool=membership_bool,
    )

    assert catalog.num_experts == 2
    assert catalog.num_cpgs == 5
    assert catalog.num_unassigned == 1
    assert int(catalog.unassigned_indices[0].item()) == 4
    assert catalog.covered_mask.sum().item() == 4

    # Row sum of mean_membership must be 1.0
    row_sums = catalog.mean_membership.sum(dim=1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    # Test deterministic hash (must use the same catalog_type as create_expert_catalog)
    hash1 = compute_catalog_hash(
        "go_biological_process", "v1", expert_ids, membership_bool, catalog.panel_hash
    )
    hash2 = compute_catalog_hash(
        "go_biological_process", "v1", expert_ids, membership_bool, catalog.panel_hash
    )
    assert hash1 == hash2
    assert catalog.catalog_hash == hash1


def test_catalog_save_and_load_roundtrip():
    cpg_sites = ["cg001", "cg002", "cg003"]
    expert_ids = ["GO:001"]
    expert_names = ["process_1"]
    membership_bool = np.array([[True, True, False]], dtype=bool)

    catalog = create_expert_catalog(
        catalog_type="go_biological_process",
        catalog_version="v1",
        cpg_sites=cpg_sites,
        expert_ids=expert_ids,
        expert_names=expert_names,
        membership_bool=membership_bool,
        metadata={"test": "data"},
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = save_expert_catalog(catalog, tmpdir)
        loaded_catalog = load_expert_catalog(save_path, cpg_sites=cpg_sites)

        assert loaded_catalog.catalog_hash == catalog.catalog_hash
        assert loaded_catalog.num_experts == catalog.num_experts
        assert loaded_catalog.num_unassigned == catalog.num_unassigned
        assert torch.equal(loaded_catalog.membership, catalog.membership)


def test_disallow_unassigned_expert_row():
    cpg_sites = ["cg001", "cg002"]
    expert_ids = ["GO:001", "GO:999"]
    expert_names = ["process_1", "unassigned"]
    membership_bool = np.array([[True, False], [False, True]], dtype=bool)

    with pytest.raises(ValueError, match="must NOT contain an 'unassigned' expert row"):
        create_expert_catalog(
            catalog_type="go",
            catalog_version="v1",
            cpg_sites=cpg_sites,
            expert_ids=expert_ids,
            expert_names=expert_names,
            membership_bool=membership_bool,
        )
