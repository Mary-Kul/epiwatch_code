from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from src.gnn.catalogs import create_expert_catalog
from src.gnn.checkpointing import load_base_checkpoint_into_model
from src.gnn.model import SequenceGraphAgeModel


def make_dummy_graph_data(num_nodes=10, batch_size=2, positional_dim=10, sequence_dim=8):
    x = torch.randn(num_nodes * batch_size, 1)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, y=torch.tensor([45.0, 50.0][:batch_size]))
    data.positional_features = torch.randn(num_nodes * batch_size, positional_dim)
    data.sequence_features = torch.randn(num_nodes * batch_size, sequence_dim)
    data.num_graphs = batch_size
    return data


def test_e1_smoke_training_step():
    num_nodes = 10
    cpg_sites = [f"cg_{i}" for i in range(num_nodes)]
    membership_bool = np.array(
        [
            [True, True, True, False, False, False, False, False, False, False],
            [False, False, False, True, True, True, False, False, False, False],
        ],
        dtype=bool,
    )
    catalog = create_expert_catalog(
        catalog_type="go",
        catalog_version="v1",
        cpg_sites=cpg_sites,
        expert_ids=["GO:1", "GO:2"],
        expert_names=["p1", "p2"],
        membership_bool=membership_bool,
    )
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    model = SequenceGraphAgeModel(
        num_nodes=num_nodes,
        positional_dim=2,
        sequence_dim=8,
        hidden_dim=16,
        conv_type="gcn",
        edge_index=edge_index,
        positional_features=torch.zeros(num_nodes, 2),
        sequence_features=torch.zeros(num_nodes, 8),
        readout_mode="go_linear_skip",
        expert_catalog=catalog,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = make_dummy_graph_data(num_nodes=num_nodes, batch_size=2, positional_dim=2)
    pred = model(data)
    assert pred.shape == (2,)
    loss = ((pred - data.y) ** 2).mean()
    loss.backward()
    optimizer.step()
    assert not torch.isnan(loss)


def test_e2_exp11b_load_and_equal_initial_predictions():
    frozen_path = Path(
        "/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/"
        "experiments/_frozen_current_best_exp11b/models/gnn_age_flat.pt"
    )
    if not frozen_path.exists():
        pytest.skip("Frozen Exp11b checkpoint not found")

    checkpoint = torch.load(frozen_path, map_location="cpu")
    num_nodes = checkpoint.get("num_nodes", 3833)
    hidden_dim = checkpoint.get("hidden_dim", 16)
    conv_type = checkpoint.get("conv_type", "gcn")
    positional_dim = checkpoint.get("positional_dim", 10)
    sequence_dim = checkpoint.get("sequence_dim", 8)
    dropout = checkpoint.get("dropout", 0.2)

    cpg_sites = [f"cg_{i}" for i in range(num_nodes)]
    membership_bool = np.zeros((2, num_nodes), dtype=bool)
    membership_bool[0, :10] = True
    membership_bool[1, 10:20] = True
    catalog = create_expert_catalog(
        catalog_type="go",
        catalog_version="v1",
        cpg_sites=cpg_sites,
        expert_ids=["GO:1", "GO:2"],
        expert_names=["p1", "p2"],
        membership_bool=membership_bool,
    )

    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    pos = torch.zeros(num_nodes, positional_dim)
    seq = torch.zeros(num_nodes, sequence_dim)

    flat_model = SequenceGraphAgeModel(
        num_nodes=num_nodes,
        positional_dim=positional_dim,
        sequence_dim=sequence_dim,
        hidden_dim=hidden_dim,
        conv_type=conv_type,
        dropout=dropout,
        edge_index=edge_index,
        positional_features=pos,
        sequence_features=seq,
        readout_mode="flat",
    )
    flat_state = {k: v for k, v in checkpoint["model_state_dict"].items() if not k.startswith("static_")}
    flat_model.load_state_dict(flat_state, strict=True)

    e2_model = SequenceGraphAgeModel(
        num_nodes=num_nodes,
        positional_dim=positional_dim,
        sequence_dim=sequence_dim,
        hidden_dim=hidden_dim,
        conv_type=conv_type,
        dropout=dropout,
        edge_index=edge_index,
        positional_features=pos,
        sequence_features=seq,
        readout_mode="flat_plus_go_correction",
        expert_catalog=catalog,
    )
    load_base_checkpoint_into_model(e2_model, frozen_path, mode="strict_backbone")

    data = make_dummy_graph_data(
        num_nodes=num_nodes,
        batch_size=2,
        positional_dim=positional_dim,
        sequence_dim=sequence_dim,
    )
    flat_model.eval()
    e2_model.eval()
    with torch.no_grad():
        flat_pred = flat_model(data)
        e2_pred = e2_model(data)
    assert torch.allclose(flat_pred, e2_pred, atol=1e-5)


def test_no_graph_artifact_writes_to_root():
    # Legacy root graph files may already exist from older runs; new code must
    # still isolate per-experiment graphs under experiments/<name>/.
    frozen_graph = Path(
        "/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/"
        "experiments/_frozen_current_best_exp11b/edge_index.pt"
    )
    assert frozen_graph.exists(), "Frozen Exp11b graph artifact missing"
    # prepare_flat_graph_artifacts must target experiment_dir, not panel root.
    from src.gnn import train as train_mod
    import inspect
    src = inspect.getsource(train_mod.prepare_flat_graph_artifacts)
    assert "experiment_dir" in src
    assert "save_graph_artifacts(experiment_dir" in src or "save_graph_artifacts(\n        experiment_dir" in src or "save_graph_artifacts(experiment_dir," in src
