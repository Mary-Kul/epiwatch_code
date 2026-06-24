import torch
from torch import nn


def _require_pyg():
    try:
        from torch_geometric.nn import GCNConv, PNAConv
    except ImportError as exc:
        raise ImportError("torch_geometric is required for the GNN model.") from exc
    return GCNConv, PNAConv


class SequenceGraphAgeModel(nn.Module):
    def __init__(
        self,
        num_nodes,
        positional_dim,
        sequence_dim=8,
        hidden_dim=32,
        conv_type="pna",
        degree=None,
        dropout=0.2,
        edge_index=None,
        edge_attr=None,
        positional_features=None,
        sequence_features=None,
        pooling_mode="flat",
        group_ids=None,
        group_names=None,
    ):
        super().__init__()
        GCNConv, PNAConv = _require_pyg()
        self.num_nodes = num_nodes
        self.conv_type = conv_type
        self.pooling_mode = pooling_mode

        # Static graph components should move with the model but stay out of checkpoints.
        if edge_index is not None:
            self.register_buffer("static_edge_index", edge_index, persistent=False)
        if edge_attr is not None and conv_type == "pna":
            self.register_buffer("static_edge_attr", edge_attr, persistent=False)
        if positional_features is not None:
            self.register_buffer("static_positional_features", positional_features, persistent=False)
        if sequence_features is not None:
            self.register_buffer("static_sequence_features", sequence_features, persistent=False)
        if pooling_mode != "flat":
            if group_ids is None:
                raise ValueError(f"group_ids are required for pooling_mode={pooling_mode}")
            if group_ids.numel() != num_nodes:
                raise ValueError("group_ids must have one entry per node")
            self.register_buffer("group_ids", group_ids.to(torch.long), persistent=False)
            self.group_names = list(group_names or [str(idx) for idx in range(int(group_ids.max().item()) + 1)])
            self.num_groups = len(self.group_names)
            if int(group_ids.max().item()) >= self.num_groups:
                raise ValueError("group_names must cover all group_ids")
        else:
            self.group_names = None
            self.num_groups = num_nodes

        self.sequence_gate = nn.Sequential(
            nn.Linear(sequence_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        self.sequence_projection = nn.Sequential(
            nn.Linear(sequence_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 2),
        )

        in_channels = 1 + positional_dim + 2
        if conv_type == "pna":
            if degree is None:
                raise ValueError("degree histogram is required for PNAConv")
            self.conv = PNAConv(
                in_channels=in_channels,
                out_channels=hidden_dim,
                aggregators=["mean", "max", "min", "std"],
                scalers=["identity", "amplification", "attenuation"],
                deg=degree,
                edge_dim=3,
            )
        elif conv_type == "gcn":
            self.conv = GCNConv(in_channels=in_channels, out_channels=hidden_dim)
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type}")

        self.node_head = nn.Linear(hidden_dim, 1)
        self.age_head = nn.Sequential(
            nn.Linear(self.num_groups, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 656),
            nn.SELU(),
            nn.Dropout(dropout),
            nn.Linear(656, 256),
            nn.ReLU(),
            nn.Linear(256, 124),
            nn.SELU(),
            nn.Linear(124, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.SELU(),
            nn.Linear(32, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )
        # Initialize last layer bias to mean age to speed up convergence
        nn.init.constant_(self.age_head[-1].bias, 47.5)
        # Start the sequence gate as an identity multiplier, not a suppressor.
        nn.init.zeros_(self.sequence_gate[2].weight)
        nn.init.zeros_(self.sequence_gate[2].bias)


    def forward(self, data):
        methyl = data.x # [B*N, 1]
        batch_size = getattr(data, "num_graphs", 1)

        # Use static buffers if available, otherwise fallback to data attributes
        if hasattr(self, "static_edge_index"):
            edge_index = self.static_edge_index
            edge_attr = getattr(self, "static_edge_attr", None)
            pos = self.static_positional_features
            seq = self.static_sequence_features

            if batch_size > 1:
                # Efficiently expand edge_index for the batch on GPU
                offsets = torch.arange(batch_size, device=methyl.device) * self.num_nodes
                edge_index = edge_index.unsqueeze(0) + offsets.view(-1, 1, 1)
                edge_index = edge_index.transpose(0, 1).reshape(2, -1)
                
                if edge_attr is not None:
                    edge_attr = edge_attr.repeat(batch_size, 1)
                
                pos = pos.repeat(batch_size, 1)
                seq = seq.repeat(batch_size, 1)
        else:
            edge_index = data.edge_index
            edge_attr = getattr(data, "edge_attr", None)
            pos = data.positional_features
            seq = data.sequence_features
            
            if seq.size(0) != methyl.size(0):
                seq = seq.repeat(batch_size, 1)
                pos = pos.repeat(batch_size, 1)

        gate = 0.5 + self.sequence_gate(seq)
        seq_proj = self.sequence_projection(seq)
        node_input = torch.cat([methyl * gate, pos, seq_proj], dim=1)

        if self.conv_type == "pna":
            h = self.conv(node_input, edge_index, edge_attr)
        else:
            h = self.conv(node_input, edge_index)
            
        h = self.node_head(h).view(-1)
        graph_embeddings = h.view(batch_size, self.num_nodes)

        # Skip connection to ensure methylation signal reaches the head.
        methyl_embeddings = methyl.view(batch_size, self.num_nodes)
        graph_embeddings = graph_embeddings + methyl_embeddings
        if self.pooling_mode != "flat":
            graph_embeddings = self._mean_pool_groups(graph_embeddings)
        
        return self.age_head(graph_embeddings).view(-1)

    def _mean_pool_groups(self, values):
        pooled = values.new_zeros(values.size(0), self.num_groups)
        pooled.index_add_(1, self.group_ids, values)
        counts = torch.bincount(self.group_ids, minlength=self.num_groups).clamp_min(1)
        return pooled / counts.to(values.device, dtype=values.dtype).view(1, -1)


def degree_histogram(edge_index, num_nodes):
    row = edge_index[1]
    degree = torch.bincount(row, minlength=num_nodes)
    return torch.bincount(degree, minlength=int(degree.max().item()) + 1).to(torch.long)

