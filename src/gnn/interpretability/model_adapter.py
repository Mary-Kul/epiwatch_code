import hashlib
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional, Union

import numpy as np
import torch
from torch_geometric.data import Data

from src.feature_sets import get_panel_3833
from src.gnn.checkpointing import load_checkpoint_v2
from src.gnn.model import SequenceGraphAgeModel, degree_histogram
from src.gnn.interpretability.config import InterpretabilityConfig

logger = logging.getLogger(__name__)


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class Exp11bModelAdapter:
    """
    Adapter for loading and querying frozen Exp11b GNN model safely without mutating checkpoints.
    Exposes full, skip (methylation age_head only), and mediated (full - skip) forward modes and gradients.
    """

    def __init__(self, config: InterpretabilityConfig):
        self.config = config
        self.experiment_dir = Path(config.experiment_dir)
        self.device = torch.device(
            config.device if torch.cuda.is_available() and config.device.startswith("cuda") else "cpu"
        )

        self.cpg_sites = get_panel_3833(config.panel_path)
        self.num_nodes = len(self.cpg_sites)

        # Baseline methylation vector
        baseline_path = self.experiment_dir / "methylation_impute.npy"
        if not baseline_path.exists():
            baseline_path = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/methylation_impute.npy")
        self.baseline_methylation = np.load(baseline_path).astype(np.float32)

        # Verify checkpoint hash
        self.checkpoint_path = self.experiment_dir / "models" / "gnn_age_flat.pt"
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Exp11b checkpoint not found at {self.checkpoint_path}")
        self.initial_ckpt_hash = compute_sha256(self.checkpoint_path)

        self._load_model()
        self.model.eval()

        # Check hash hasn't changed
        post_load_hash = compute_sha256(self.checkpoint_path)
        if self.initial_ckpt_hash != post_load_hash:
            raise RuntimeError("CRITICAL ERROR: Checkpoint file was mutated during model loading!")

    def _load_model(self):
        checkpoint = load_checkpoint_v2(self.checkpoint_path, map_location="cpu")
        artifacts_dir = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833")

        if (self.experiment_dir / "edge_index.pt").exists():
            graph_dir = self.experiment_dir
        else:
            graph_dir = artifacts_dir

        self.edge_index = torch.load(graph_dir / "edge_index.pt", map_location="cpu")
        self.edge_attr = torch.load(graph_dir / "edge_attr.pt", map_location="cpu")
        self.positional_features = torch.as_tensor(
            np.load(artifacts_dir / "positional_features.npy"), dtype=torch.float32
        )
        self.sequence_features = torch.as_tensor(
            np.load(artifacts_dir / "sequence_features.npy"), dtype=torch.float32
        )

        conv_type = checkpoint.get("conv_type", "gcn")
        dropout = checkpoint.get("dropout", 0.2)
        degree = degree_histogram(self.edge_index, self.num_nodes) if conv_type == "pna" else None

        self.model = SequenceGraphAgeModel(
            num_nodes=self.num_nodes,
            positional_dim=self.positional_features.shape[1],
            sequence_dim=self.sequence_features.shape[1],
            hidden_dim=checkpoint.get("hidden_dim", 16),
            conv_type=conv_type,
            degree=degree,
            dropout=dropout,
            edge_index=self.edge_index,
            edge_attr=self.edge_attr if conv_type == "pna" else None,
            positional_features=self.positional_features,
            sequence_features=self.sequence_features,
            pooling_mode="flat",
            readout_mode="flat",
        )

        state_dict = {
            k: v for k, v in checkpoint["model_state_dict"].items() if not k.startswith("static_")
        }
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)

    def verify_checkpoint_integrity(self) -> bool:
        current_hash = compute_sha256(self.checkpoint_path)
        return current_hash == self.initial_ckpt_hash

    def forward_decomposed(
        self, x_tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes full, skip, and mediated outputs for methylation tensor x_tensor [B, N].
        - full: normal forward (methyl + gcn)
        - skip: age_head(methyl) only (bypassing gcn conv path)
        - mediated: full - skip
        """
        self.model.eval()
        if x_tensor.ndim == 1:
            x_tensor = x_tensor.unsqueeze(0)
        batch_size, num_nodes = x_tensor.shape
        assert num_nodes == self.num_nodes, f"Expected {self.num_nodes} CpGs, got {num_nodes}"

        methyl = x_tensor.view(batch_size * num_nodes, 1)

        if hasattr(self.model, "static_edge_index"):
            edge_index = self.model.static_edge_index
            pos = self.model.static_positional_features
            seq = self.model.static_sequence_features

            if batch_size > 1:
                offsets = torch.arange(batch_size, device=methyl.device) * self.num_nodes
                edge_index = edge_index.unsqueeze(0) + offsets.view(-1, 1, 1)
                edge_index = edge_index.transpose(0, 1).reshape(2, -1)
                pos = pos.repeat(batch_size, 1)
                seq = seq.repeat(batch_size, 1)
        else:
            edge_index = self.edge_index.to(self.device)
            pos = self.positional_features.to(self.device)
            seq = self.sequence_features.to(self.device)
            if seq.size(0) != methyl.size(0):
                seq = seq.repeat(batch_size, 1)
                pos = pos.repeat(batch_size, 1)

        gate = self.model.sequence_gate(seq)
        seq_proj = self.model.sequence_projection(seq)
        node_input = torch.cat([methyl * gate, pos, seq_proj], dim=1)

        if self.model.conv_type == "pna":
            edge_attr = getattr(self.model, "static_edge_attr", None)
            if batch_size > 1 and edge_attr is not None:
                edge_attr = edge_attr.repeat(batch_size, 1)
            h = self.model.conv(node_input, edge_index, edge_attr)
        else:
            h = self.model.conv(node_input, edge_index)

        h = self.model.node_head(h).view(-1)
        conv_embeddings = h.view(batch_size, self.num_nodes)
        methyl_embeddings = x_tensor

        full_embeddings = conv_embeddings + methyl_embeddings
        skip_embeddings = methyl_embeddings

        pred_full = self.model.age_head(full_embeddings).view(-1)
        pred_skip = self.model.age_head(skip_embeddings).view(-1)
        pred_mediated = pred_full - pred_skip

        return pred_full, pred_skip, pred_mediated

    def predict(self, x: np.ndarray, mode: str = "full") -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        x: numpy array of shape [B, N] or [N]
        mode: 'full', 'skip', 'mediated', or 'all'
        Returns: predicted ages numpy array [B] or tuple of 3 arrays if mode == 'all'
        """
        if x.ndim == 1:
            x = x[None, :]
        batch_size, num_nodes = x.shape
        assert num_nodes == self.num_nodes

        with torch.no_grad():
            x_tensor = torch.as_tensor(x, dtype=torch.float32, device=self.device)
            pred_full, pred_skip, pred_mediated = self.forward_decomposed(x_tensor)

            p_full = pred_full.cpu().numpy()
            p_skip = pred_skip.cpu().numpy()
            p_med = pred_mediated.cpu().numpy()

            if mode == "full":
                return p_full
            elif mode == "skip":
                return p_skip
            elif mode == "mediated":
                return p_med
            elif mode == "all":
                return p_full, p_skip, p_med
            else:
                raise ValueError(f"Unknown prediction mode: {mode}")

    def get_decomposed_gradients(
        self, x_interp: torch.Tensor
    ) -> Tuple[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ]:
        """
        x_interp: torch.Tensor of shape [B, N] on self.device with requires_grad=True
        Returns:
            (pred_full, pred_skip, pred_mediated), (grad_full, grad_skip, grad_mediated)
        """
        pred_full, pred_skip, pred_mediated = self.forward_decomposed(x_interp)

        grad_full = torch.autograd.grad(pred_full.sum(), x_interp, retain_graph=True)[0]
        grad_skip = torch.autograd.grad(pred_skip.sum(), x_interp, retain_graph=False)[0]
        grad_mediated = grad_full - grad_skip

        return (pred_full, pred_skip, pred_mediated), (grad_full, grad_skip, grad_mediated)
