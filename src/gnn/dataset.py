from pathlib import Path

import numpy as np

from src.data_loading import build_xy


def require_torch():
    try:
        import torch
        from torch_geometric.data import Data
    except ImportError as exc:
        raise ImportError("torch and torch_geometric are required for GNN training. Rebuild the container with requirements.txt.") from exc
    return torch, Data


class MethylationGraphDataset:
    def __init__(self, sample_ids, sample_metadata, cpg_sites, data_root, artifacts_dir, graph_artifacts_dir=None, max_samples=None):
        torch, Data = require_torch()
        self.torch = torch
        self.Data = Data
        self.sample_ids = list(sample_ids)
        if max_samples:
            self.sample_ids = self.sample_ids[:max_samples]

        self.x_methyl, self.y_age, _, self.sample_ids = build_xy(
            self.sample_ids,
            sample_metadata,
            cpg_sites,
            data_root,
        )
        artifacts_dir = Path(artifacts_dir)
        graph_dir = Path(graph_artifacts_dir or artifacts_dir)

        # Load from graph_dir if exists, else fallback to artifacts_dir
        if (graph_dir / "methylation_impute.npy").exists():
            impute_values = np.load(graph_dir / "methylation_impute.npy")
        else:
            impute_values = np.load(artifacts_dir / "methylation_impute.npy")

        self.x_methyl = np.where(np.isnan(self.x_methyl), impute_values[None, :], self.x_methyl).astype(np.float32)

        self.positional_features = torch.as_tensor(np.load(artifacts_dir / "positional_features.npy"), dtype=torch.float32)
        self.sequence_features = torch.as_tensor(np.load(artifacts_dir / "sequence_features.npy"), dtype=torch.float32)

        if (graph_dir / "edge_index.pt").exists():
            self.edge_index = torch.load(graph_dir / "edge_index.pt", map_location="cpu")
            self.edge_attr = torch.load(graph_dir / "edge_attr.pt", map_location="cpu")
        else:
            self.edge_index = torch.load(artifacts_dir / "edge_index.pt", map_location="cpu")
            self.edge_attr = torch.load(artifacts_dir / "edge_attr.pt", map_location="cpu")

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        methyl = self.torch.as_tensor(self.x_methyl[idx], dtype=self.torch.float32).view(-1, 1)

        if idx < 2:
            print(f"DEBUG: Sample {idx} methyl mean: {float(methyl.mean())} std: {float(methyl.std())} first 5: {methyl[:5].flatten().tolist()}")

        # Only return what changes per sample
        data = self.Data(
            x=methyl,
            y=self.torch.as_tensor([self.y_age[idx]], dtype=self.torch.float32),
            sample_id=self.sample_ids[idx],
        )
        return data

