import torch
from src.gnn.catalogs import create_expert_catalog
from src.gnn.go_readouts import (
    GoCorrectionReadout,
    GoGatedReadout,
    GoLinearSkipReadout,
    pool_expert_features,
)


def test_pool_expert_features():
    cpg_scores = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    membership = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=torch.bool)
    mean_membership = torch.tensor([[0.5, 0.5, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0]], dtype=torch.float32)

    features = pool_expert_features(cpg_scores, membership, mean_membership)
    assert features.shape == (1, 2, 3)  # [B=1, T=2, 3]

    # Expert 0 (CpG 0, 1): mean=1.5, max=2.0, min=1.0
    assert torch.isclose(features[0, 0, 0], torch.tensor(1.5))
    assert torch.isclose(features[0, 0, 1], torch.tensor(2.0))
    assert torch.isclose(features[0, 0, 2], torch.tensor(1.0))


def test_e1_go_linear_skip_readout():
    cpg_sites = ["cg1", "cg2", "cg3", "cg4"]
    catalog = create_expert_catalog(
        catalog_type="go",
        catalog_version="v1",
        cpg_sites=cpg_sites,
        expert_ids=["GO:1"],
        expert_names=["process_1"],
        membership_bool=torch.tensor([[True, True, False, False]]).numpy(),
    )

    readout = GoLinearSkipReadout(
        num_experts=catalog.num_experts, unassigned_indices=catalog.unassigned_indices
    )

    cpg_scores = torch.randn(2, 4)
    output = readout(cpg_scores, catalog)
    assert output.shape == (2,)


def test_e2_go_correction_readout_zero_init():
    cpg_sites = ["cg1", "cg2", "cg3", "cg4"]
    catalog = create_expert_catalog(
        catalog_type="go",
        catalog_version="v1",
        cpg_sites=cpg_sites,
        expert_ids=["GO:1"],
        expert_names=["process_1"],
        membership_bool=torch.tensor([[True, True, False, False]]).numpy(),
    )

    correction_readout = GoCorrectionReadout(num_experts=catalog.num_experts)

    cpg_scores = torch.randn(4, 4)
    correction = correction_readout(cpg_scores, catalog)

    # Initial output MUST be exactly 0.0
    assert torch.allclose(correction, torch.zeros_like(correction), atol=1e-7)
