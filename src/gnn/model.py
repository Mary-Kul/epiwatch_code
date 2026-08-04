import torch
from torch import nn

from src.gnn.catalogs import ExpertCatalog
from src.gnn.go_readouts import GoGatedReadout, GoLinearSkipReadout, GoCorrectionReadout

# Re-export for backwards compatibility
__all__ = [
    "GoGatedReadout",
    "GoLinearSkipReadout",
    "GoCorrectionReadout",
    "SequenceGraphAgeModel",
    "degree_histogram",
]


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
        readout_mode=None,
        group_ids=None,
        group_names=None,
        sanity_check=False,
        group_head_dim=1,
        group_combiner=None,
        attention_variant="standard",
        attn_dim=32,
        attn_heads=4,
        attn_ff=64,
        attn_layers=2,
        membership_matrix=None,
        expert_catalog=None,
    ):
        super().__init__()
        GCNConv, PNAConv = _require_pyg()
        self.num_nodes = num_nodes
        self.conv_type = conv_type
        self.pooling_mode = pooling_mode
        self.readout_mode = readout_mode or pooling_mode
        self.expert_catalog = expert_catalog
        self.sanity_check = sanity_check
        self.group_combiner = group_combiner
        self.attention_variant = attention_variant
        self.group_head_dim = int(group_head_dim)
        self.attn_dim = attn_dim
        self.attn_heads = attn_heads
        self.attn_ff = attn_ff
        self.attn_layers = attn_layers
        self._use_group_combiner = group_combiner is not None and self.readout_mode not in {
            "flat",
            "go_expert",
            "go_linear_skip",
            "flat_plus_go_correction",
        }

        # Static graph components should move with the model but stay out of checkpoints.
        if edge_index is not None:
            self.register_buffer("static_edge_index", edge_index, persistent=False)
        if edge_attr is not None and conv_type == "pna":
            self.register_buffer("static_edge_attr", edge_attr, persistent=False)
        if positional_features is not None:
            self.register_buffer("static_positional_features", positional_features, persistent=False)
        if sequence_features is not None:
            self.register_buffer("static_sequence_features", sequence_features, persistent=False)

        if self.readout_mode not in {"flat", "go_expert", "go_linear_skip", "flat_plus_go_correction"}:
            if group_ids is None:
                raise ValueError(f"group_ids are required for readout_mode={self.readout_mode}")
            if group_ids.numel() != num_nodes:
                raise ValueError("group_ids must have one entry per node")
            self.register_buffer("group_ids", group_ids.to(torch.long), persistent=False)
            self.group_names = list(group_names or [str(idx) for idx in range(int(group_ids.max().item()) + 1)])
            self.num_groups = len(self.group_names)
            if int(group_ids.max().item()) >= self.num_groups:
                raise ValueError("group_names must cover all group_ids")
        elif self.readout_mode == "flat_plus_go_correction":
            # Flat age head still operates over all CpG nodes.
            self.group_names = list(group_names) if group_names else (
                list(expert_catalog.expert_names) if expert_catalog is not None else None
            )
            self.num_groups = num_nodes
        elif self.readout_mode in {"go_expert", "go_linear_skip"}:
            if group_names:
                self.group_names = list(group_names)
                self.num_groups = len(self.group_names)
            elif expert_catalog is not None:
                self.group_names = list(expert_catalog.expert_names)
                self.num_groups = len(self.group_names)
            else:
                self.group_names = None
                self.num_groups = num_nodes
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

        # Readout initialization based on readout_mode
        if self.readout_mode == "go_expert":
            if membership_matrix is None:
                raise ValueError("membership_matrix is required for go_expert pooling")
            self.register_buffer("membership_matrix", membership_matrix)
            self.go_readout = GoGatedReadout(num_experts=membership_matrix.size(0))
        elif self.readout_mode == "go_linear_skip":
            num_experts = (
                expert_catalog.num_experts
                if expert_catalog is not None
                else (membership_matrix.size(0) if membership_matrix is not None else 0)
            )
            unassigned_indices = (
                expert_catalog.unassigned_indices
                if expert_catalog is not None
                else torch.empty(0, dtype=torch.long)
            )
            if membership_matrix is not None and expert_catalog is None:
                self.register_buffer("membership_matrix", membership_matrix)
            self.go_readout = GoLinearSkipReadout(
                num_experts=num_experts, unassigned_indices=unassigned_indices
            )
        elif self.readout_mode == "flat_plus_go_correction":
            num_experts = (
                expert_catalog.num_experts
                if expert_catalog is not None
                else (membership_matrix.size(0) if membership_matrix is not None else 0)
            )
            if membership_matrix is not None and expert_catalog is None:
                self.register_buffer("membership_matrix", membership_matrix)
            self.go_readout = GoCorrectionReadout(num_experts=num_experts)
            self.alpha = nn.Parameter(torch.tensor(1.0))
            self._build_flat_age_head(dropout, sanity_check)

        if self._use_group_combiner:
            if group_combiner not in {"additive", "attention", "transformer", "token_attention", "token_transformer"}:
                raise ValueError(f"Unsupported group_combiner: {group_combiner}")
            self._build_group_heads(dropout)
            self._build_combiner(dropout)
        elif self.readout_mode == "chromosome":
            self.chromosome_heads = nn.ModuleList()
            for group_idx in range(self.num_groups):
                cpg_count = int((self.group_ids == group_idx).sum().item())
                if cpg_count == 0:
                    raise ValueError(f"Chromosome group {group_idx} has no CpG sites")

                if sanity_check:
                    self.chromosome_heads.append(
                        nn.Sequential(
                            nn.Linear(cpg_count, 1),
                        )
                    )
                else:
                    self.chromosome_heads.append(
                        nn.Sequential(
                            nn.Linear(cpg_count, 128),
                            nn.ReLU(),
                            nn.Dropout(dropout),
                            nn.Linear(128, 64),
                            nn.ReLU(),
                            nn.Linear(64, 32),
                            nn.ReLU(),
                            nn.Linear(32, 1),
                        )
                    )

            if sanity_check:
                self.age_head = nn.Sequential(
                    nn.Linear(self.num_groups, 32),
                    nn.ReLU(),
                    nn.Linear(32, 1),
                )
                nn.init.constant_(self.age_head[-1].bias, 47.5)
            else:
                self.age_head = nn.Linear(self.num_groups, 1)
                nn.init.constant_(self.age_head.bias, 47.5)
        elif self.readout_mode == "flat":
            self._build_flat_age_head(dropout, sanity_check)

        # Start sequence gate as identity multiplier
        nn.init.zeros_(self.sequence_gate[2].weight)
        nn.init.zeros_(self.sequence_gate[2].bias)

    def _build_flat_age_head(self, dropout, sanity_check):
        if sanity_check:
            self.age_head = nn.Sequential(
                nn.Linear(self.num_groups, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            nn.init.constant_(self.age_head[-1].bias, 47.5)
        elif self.num_groups > 512:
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
            nn.init.constant_(self.age_head[-1].bias, 47.5)
        else:
            self.age_head = nn.Sequential(
                nn.Linear(self.num_groups, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            nn.init.constant_(self.age_head[-1].bias, 47.5)

    def forward(self, data):
        methyl = data.x  # [B*N, 1]
        batch_size = getattr(data, "num_graphs", 1)

        if hasattr(self, "static_edge_index"):
            edge_index = self.static_edge_index
            edge_attr = getattr(self, "static_edge_attr", None)
            pos = self.static_positional_features
            seq = self.static_sequence_features

            if batch_size > 1:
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

        gate = self.sequence_gate(seq)
        seq_proj = self.sequence_projection(seq)
        node_input = torch.cat([methyl * gate, pos, seq_proj], dim=1)

        if self.conv_type == "pna":
            h = self.conv(node_input, edge_index, edge_attr)
        else:
            h = self.conv(node_input, edge_index)

        h = self.node_head(h).view(-1)
        graph_embeddings = h.view(batch_size, self.num_nodes)

        # Skip connection: raw methylation
        methyl_embeddings = methyl.view(batch_size, self.num_nodes)
        graph_embeddings = graph_embeddings + methyl_embeddings

        if self.readout_mode == "go_expert":
            return self.go_readout(graph_embeddings, self.membership_matrix)

        if self.readout_mode == "go_linear_skip":
            cat_or_mat = self.expert_catalog if self.expert_catalog is not None else self.membership_matrix
            return self.go_readout(graph_embeddings, cat_or_mat)

        if self.readout_mode == "flat_plus_go_correction":
            flat_age = self.age_head(graph_embeddings).view(-1)
            cat_or_mat = self.expert_catalog if self.expert_catalog is not None else self.membership_matrix
            correction = self.go_readout(graph_embeddings, cat_or_mat).view(-1)
            return flat_age + self.alpha * correction

        if self._use_group_combiner:
            group_repr = self._encode_groups(graph_embeddings)
            return self._combine_groups(group_repr).view(-1)

        if self.readout_mode == "chromosome":
            chromosome_scores = []
            for group_idx, head in enumerate(self.chromosome_heads):
                group_mask = self.group_ids == group_idx
                group_features = graph_embeddings[:, group_mask]
                chromosome_scores.append(head(group_features))
            chromosome_scores = torch.cat(chromosome_scores, dim=1)
            return self.age_head(chromosome_scores).view(-1)

        if self.readout_mode not in {"flat"}:
            graph_embeddings = self._mean_pool_groups(graph_embeddings)

        return self.age_head(graph_embeddings).view(-1)

    def _build_group_heads(self, dropout):
        self.group_heads = nn.ModuleList()
        for group_idx in range(self.num_groups):
            cpg_count = int((self.group_ids == group_idx).sum().item())
            if cpg_count == 0:
                raise ValueError(f"Group {group_idx} has no CpG sites")
            self.group_heads.append(
                nn.Sequential(
                    nn.Linear(cpg_count, 128),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Linear(64, self.group_head_dim),
                )
            )

    def _build_combiner(self, dropout):
        k = self.group_head_dim
        num_groups = self.num_groups
        uses_additive_base = self.group_combiner in {"additive", "attention", "transformer"}
        uses_token_combiner = self.group_combiner in {
            "attention",
            "transformer",
            "token_attention",
            "token_transformer",
        }

        if uses_additive_base:
            self.additive_weight = nn.Parameter(torch.empty(num_groups, k))
            nn.init.normal_(self.additive_weight, std=0.02)
            self.additive_bias = nn.Parameter(torch.zeros(num_groups))
            self.global_bias = nn.Parameter(torch.tensor(47.5))

        if uses_token_combiner:
            d = self.attn_dim
            self.token_proj = nn.Linear(k, d)
            self.group_embed = nn.Embedding(num_groups, d)
            if uses_additive_base:
                nn.init.normal_(self.group_embed.weight, std=0.02)
            else:
                nn.init.zeros_(self.group_embed.weight)
            self.token_norm = nn.LayerNorm(d)
            self.age_head = nn.Linear(d, 1)
            if uses_additive_base:
                nn.init.normal_(self.age_head.weight, std=0.01)
                nn.init.zeros_(self.age_head.bias)
            else:
                self.token_baseline = nn.Linear(num_groups * k, 1)
                nn.init.normal_(self.token_baseline.weight, std=0.02)
                nn.init.constant_(self.token_baseline.bias, 47.5)
                self.attention_scale = nn.Parameter(torch.tensor(0.01))
                nn.init.xavier_uniform_(self.age_head.weight)
                nn.init.zeros_(self.age_head.bias)
            if self.group_combiner in {"attention", "token_attention"}:
                self.query = nn.Parameter(torch.randn(d) / (d**0.5))
                self.attn = nn.MultiheadAttention(
                    d, self.attn_heads, dropout=dropout, batch_first=True
                )
            else:
                self.cls_token = nn.Parameter(torch.randn(d) / (d**0.5))
                layer = nn.TransformerEncoderLayer(
                    d_model=d,
                    nhead=self.attn_heads,
                    dim_feedforward=self.attn_ff,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=self.attn_layers)

    def _encode_groups(self, graph_embeddings):
        reps = []
        for group_idx, head in enumerate(self.group_heads):
            group_mask = self.group_ids == group_idx
            reps.append(head(graph_embeddings[:, group_mask]))
        return torch.stack(reps, dim=1)

    def _additive_readout(self, group_repr):
        contrib = (group_repr * self.additive_weight.unsqueeze(0)).sum(-1) + self.additive_bias
        return contrib.sum(1) + self.global_bias

    def _combine_groups(self, group_repr):
        if self.group_combiner == "additive":
            return self._additive_readout(group_repr)

        batch_size = group_repr.size(0)
        group_idx = torch.arange(self.num_groups, device=group_repr.device)
        tokens = self.token_norm(
            self.token_proj(group_repr) + self.group_embed(group_idx).unsqueeze(0)
        )
        if self.group_combiner in {"attention", "token_attention"}:
            query = self.query.view(1, 1, -1).expand(batch_size, 1, -1)
            context, _ = self.attn(query, tokens, tokens)
            correction = self.age_head(context.squeeze(1)).view(-1)
        else:
            cls = self.cls_token.view(1, 1, -1).expand(batch_size, 1, -1)
            sequence = torch.cat([cls, tokens], dim=1)
            encoded = self.encoder(sequence)
            correction = self.age_head(encoded[:, 0]).view(-1)
        if self.group_combiner in {"token_attention", "token_transformer"}:
            baseline = self.token_baseline(group_repr.flatten(1)).view(-1)

            if self.attention_variant == "scheduled":
                progress = (getattr(self, "current_epoch", 1) - 1) / max(
                    1, getattr(self, "total_epochs", 140) - 1
                )
                alpha = 0.1 + 0.9 * progress
                beta = 1.0 - 0.9 * progress
                return beta * baseline + alpha * correction
            elif self.attention_variant == "auxiliary":
                self.aux_pred = correction + 47.5
                return baseline + correction
            elif self.attention_variant == "path_dropout":
                if self.training and torch.rand(1).item() < 0.3:
                    return correction + 47.5
                return baseline + correction

            return baseline + self.attention_scale * correction
        return self._additive_readout(group_repr) + correction

    def _mean_pool_groups(self, values):
        pooled = values.new_zeros(values.size(0), self.num_groups)
        pooled.index_add_(1, self.group_ids, values)
        counts = torch.bincount(self.group_ids, minlength=self.num_groups).clamp_min(1)
        return pooled / counts.to(values.device, dtype=values.dtype).view(1, -1)


def degree_histogram(edge_index, num_nodes):
    row = edge_index[1]
    degree = torch.bincount(row, minlength=num_nodes)
    return torch.bincount(degree, minlength=int(degree.max().item()) + 1).to(torch.long)
