import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import FastRGCNConv, RGCNConv

from src.data_loading import build_xy, load_split_info
from src.feature_sets import get_panel_3833
from src.gnn.groups import load_annotations, load_chromosome_groups

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

RELATION_NAMES = {
    0: "functional",
    1: "chromosome",
    2: "proximity",
}


def compute_impute_values(x_train):
    values = np.nanmean(x_train, axis=0).astype(np.float32)
    return np.nan_to_num(values, nan=0.0)


def impute_matrix(x, impute_values):
    return np.where(np.isnan(x), impute_values[None, :], x).astype(np.float32)


def build_multirelation_graph(x_train, annotations, config):
    """Build edge_index plus edge_type by splitting the current edge mask into its three branches."""
    impute_values = compute_impute_values(x_train)
    x = impute_matrix(x_train, impute_values)

    logger.info("Computing Pearson correlation matrix for %d CpG sites", x.shape[1])
    corr = np.corrcoef(x, rowvar=False).astype(np.float32)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)

    chrom = annotations["chrom"].fillna("").astype(str).to_numpy()
    pos = annotations["pos"].to_numpy(dtype=float)
    gene = annotations["gene_first"].fillna("").astype(str).to_numpy()

    same_chrom = chrom[:, None] == chrom[None, :]
    known_chrom = (chrom[:, None] != "") & (chrom[None, :] != "")
    same_chrom = same_chrom & known_chrom
    genomic_distance = np.abs(pos[:, None] - pos[None, :])
    local = same_chrom & np.isfinite(genomic_distance) & (genomic_distance < config.local_distance_bp)

    abs_corr = np.abs(corr)
    
    # Define potential relations
    full_relation_masks = {
        0: abs_corr > config.corr_threshold,
        1: same_chrom & (abs_corr > config.same_chrom_corr_threshold),
        2: local & (abs_corr > config.local_corr_threshold),
    }
    
    # Filter based on relation_mode
    allowed_ids = {0, 1, 2}
    if config.relation_mode == "functional_only":
        allowed_ids = {0}
    elif config.relation_mode == "functional_chromosome":
        allowed_ids = {0, 1}
    elif config.relation_mode == "all":
        allowed_ids = {0, 1, 2}
    else:
        logger.warning("Unknown relation_mode '%s', defaulting to 'all'", config.relation_mode)
        allowed_ids = {0, 1, 2}
        
    relation_masks = {rid: mask for rid, mask in full_relation_masks.items() if rid in allowed_ids}
    
    for mask in relation_masks.values():
        np.fill_diagonal(mask, False)

    edges = []
    types = []
    diagnostics = {}
    
    # Map original IDs to continuous 0..N-1 range for RGCN
    sorted_allowed = sorted(list(allowed_ids))
    id_map = {old_id: new_id for new_id, old_id in enumerate(sorted_allowed)}
    
    for relation_id in sorted_allowed:
        mask = relation_masks[relation_id]
        src, dst = np.nonzero(mask)
        edges.append(np.vstack([src, dst]).astype(np.int64))
        types.append(np.full(src.shape[0], id_map[relation_id], dtype=np.int64))

        same_gene = (gene[src] != "") & (gene[src] == gene[dst])
        diagnostics[RELATION_NAMES[relation_id]] = {
            "num_edges": int(src.shape[0]),
            "same_gene_fraction": float(same_gene.mean()) if src.shape[0] else 0.0,
        }
        logger.info(
            "Relation %d (%s) -> mapped to %d: %d edges, same_gene_fraction=%.4f",
            relation_id,
            RELATION_NAMES[relation_id],
            id_map[relation_id],
            src.shape[0],
            diagnostics[RELATION_NAMES[relation_id]]["same_gene_fraction"],
        )

    non_empty_edges = [edge for edge in edges if edge.shape[1] > 0]
    non_empty_types = [edge_type for edge_type in types if edge_type.shape[0] > 0]
    edge_index = np.concatenate(non_empty_edges, axis=1) if non_empty_edges else np.empty((2, 0), dtype=np.int64)
    edge_type = np.concatenate(non_empty_types).astype(np.int64) if non_empty_types else np.empty((0,), dtype=np.int64)

    intersections = {}
    for i, left in enumerate(sorted_allowed):
        for j, right in enumerate(sorted_allowed):
            if i >= j: continue
            intersections[f"{RELATION_NAMES[left]}__{RELATION_NAMES[right]}"] = int(
                np.logical_and(relation_masks[left], relation_masks[right]).sum()
            )

    metadata = {
        "num_nodes": int(x.shape[1]),
        "num_train_samples": int(x.shape[0]),
        "num_edges": int(edge_index.shape[1]),
        "relation_mode": config.relation_mode,
        "num_relations": len(allowed_ids),
        "relation_names": {str(id_map[rid]): RELATION_NAMES[rid] for rid in sorted_allowed},
        "relation_counts": {str(id_map[rid]): int((edge_type == id_map[rid]).sum()) for rid in sorted_allowed},
        "relation_diagnostics": diagnostics,
        "relation_intersections": intersections,
        "thresholds": {
            "corr_threshold": config.corr_threshold,
            "same_chrom_corr_threshold": config.same_chrom_corr_threshold,
            "local_corr_threshold": config.local_corr_threshold,
            "local_distance_bp": config.local_distance_bp,
        },
    }
    return edge_index, edge_type, impute_values, metadata


def save_multirelation_graph(output_dir, edge_index, edge_type, impute_values, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.as_tensor(edge_index, dtype=torch.long), output_dir / "edge_index.pt")
    torch.save(torch.as_tensor(edge_type, dtype=torch.long), output_dir / "edge_type.pt")
    np.save(output_dir / "methylation_impute.npy", impute_values.astype(np.float32))
    with open(output_dir / "graph_metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)


class MultiRelationGraphDataset:
    def __init__(
        self,
        sample_ids,
        sample_metadata,
        cpg_sites,
        data_root,
        base_artifacts_dir,
        graph_artifacts_dir,
        max_samples=None,
    ):
        self.sample_ids = list(sample_ids)
        if max_samples is not None:
            self.sample_ids = self.sample_ids[:max_samples]

        self.x_methyl, self.y_age, _, self.sample_ids = build_xy(
            self.sample_ids,
            sample_metadata,
            cpg_sites,
            data_root,
        )

        base_artifacts_dir = Path(base_artifacts_dir)
        graph_artifacts_dir = Path(graph_artifacts_dir)
        impute_values = np.load(graph_artifacts_dir / "methylation_impute.npy")
        self.x_methyl = impute_matrix(self.x_methyl, impute_values)

        self.positional_features = torch.as_tensor(
            np.load(base_artifacts_dir / "positional_features.npy"), dtype=torch.float32
        )
        self.sequence_features = torch.as_tensor(
            np.load(base_artifacts_dir / "sequence_features.npy"), dtype=torch.float32
        )
        self.edge_index = torch.load(graph_artifacts_dir / "edge_index.pt", map_location="cpu", weights_only=True)
        self.edge_type = torch.load(graph_artifacts_dir / "edge_type.pt", map_location="cpu", weights_only=True)

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        return Data(
            x=torch.as_tensor(self.x_methyl[idx], dtype=torch.float32).view(-1, 1),
            y=torch.as_tensor([self.y_age[idx]], dtype=torch.float32),
            sample_id=self.sample_ids[idx],
        )


class MultiRelationChromosomeAgeModel(nn.Module):
    def __init__(
        self,
        num_nodes,
        positional_dim,
        sequence_dim,
        hidden_dim,
        dropout,
        edge_index,
        edge_type,
        positional_features,
        sequence_features,
        group_ids,
        group_names,
        group_head_dim,
        graph_residual_scale_init,
        num_relations=3,
        use_fast_rgcn=False,
    ):
        super().__init__()
        if group_ids.numel() != num_nodes:
            raise ValueError("group_ids must have one entry per node")

        self.num_nodes = num_nodes
        self.group_names = list(group_names)
        self.num_groups = len(self.group_names)
        self.group_head_dim = int(group_head_dim)
        self.num_relations = num_relations

        self.register_buffer("static_edge_index", edge_index.to(torch.long), persistent=False)
        self.register_buffer("static_edge_type", edge_type.to(torch.long), persistent=False)
        self.register_buffer("static_positional_features", positional_features, persistent=False)
        self.register_buffer("static_sequence_features", sequence_features, persistent=False)
        self.register_buffer("group_ids", group_ids.to(torch.long), persistent=False)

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
        conv_cls = FastRGCNConv if use_fast_rgcn else RGCNConv
        self.conv = conv_cls(in_channels, hidden_dim, num_relations=self.num_relations)
        self.node_head = nn.Linear(hidden_dim, 1)
        self.graph_residual_scale = nn.Parameter(torch.tensor(float(graph_residual_scale_init)))

        self.group_heads = nn.ModuleList()
        for group_idx in range(self.num_groups):
            cpg_count = int((self.group_ids == group_idx).sum().item())
            if cpg_count == 0:
                raise ValueError(f"Chromosome group {group_idx} has no CpG sites")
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

        self.additive_weight = nn.Parameter(torch.empty(self.num_groups, self.group_head_dim))
        nn.init.normal_(self.additive_weight, std=0.02)
        self.additive_bias = nn.Parameter(torch.zeros(self.num_groups))
        self.global_bias = nn.Parameter(torch.tensor(47.5))
        nn.init.zeros_(self.sequence_gate[2].weight)
        nn.init.zeros_(self.sequence_gate[2].bias)

    def forward(self, data):
        methyl = data.x
        batch_size = getattr(data, "num_graphs", 1)
        edge_index = self.static_edge_index
        edge_type = self.static_edge_type
        pos = self.static_positional_features
        seq = self.static_sequence_features

        if batch_size > 1:
            offsets = torch.arange(batch_size, device=methyl.device) * self.num_nodes
            edge_index = edge_index.unsqueeze(0) + offsets.view(-1, 1, 1)
            edge_index = edge_index.transpose(0, 1).reshape(2, -1)
            edge_type = edge_type.repeat(batch_size)
            pos = pos.repeat(batch_size, 1)
            seq = seq.repeat(batch_size, 1)

        gate = self.sequence_gate(seq)
        seq_proj = self.sequence_projection(seq)
        node_input = torch.cat([methyl * gate, pos, seq_proj], dim=1)

        h = self.conv(node_input, edge_index, edge_type)
        node_scores = self.node_head(h).view(-1)
        graph_embeddings = node_scores.view(batch_size, self.num_nodes)
        graph_embeddings = methyl.view(batch_size, self.num_nodes) + self.graph_residual_scale * graph_embeddings

        group_reps = []
        for group_idx, head in enumerate(self.group_heads):
            group_mask = self.group_ids == group_idx
            group_reps.append(head(graph_embeddings[:, group_mask]))
        group_reps = torch.stack(group_reps, dim=1)

        contrib = (group_reps * self.additive_weight.unsqueeze(0)).sum(-1) + self.additive_bias
        return contrib.sum(1) + self.global_bias


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def experiment_dir(args):
    return Path(args.artifacts_dir) / "experiments" / args.experiment_name


def select_graph_train_ids(train_ids, args):
    limit = args.sanity_graph_samples if args.sanity_check else args.graph_max_train_samples
    if limit is not None:
        return train_ids[:limit]
    return train_ids


def prepare_graph_artifacts(args, cpg_sites, splits, sample_metadata):
    base_artifacts_dir = Path(args.artifacts_dir)
    output_dir = experiment_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ids = list(splits["train"])
    graph_train_ids = select_graph_train_ids(train_ids, args)
    logger.info("Building multi-relation graph from %d train samples", len(graph_train_ids))
    x_train, _, _, _ = build_xy(graph_train_ids, sample_metadata, cpg_sites, args.data_root)
    annotations = load_annotations(base_artifacts_dir, cpg_sites=cpg_sites, annotation_path=args.annotation_path)
    edge_index, edge_type, impute_values, metadata = build_multirelation_graph(x_train, annotations, args)
    save_multirelation_graph(output_dir, edge_index, edge_type, impute_values, metadata)
    return output_dir, edge_index, edge_type, metadata


def load_static_tensors(args, graph_dir, cpg_sites):
    base_artifacts_dir = Path(args.artifacts_dir)
    edge_index = torch.load(Path(graph_dir) / "edge_index.pt", map_location="cpu", weights_only=True)
    edge_type = torch.load(Path(graph_dir) / "edge_type.pt", map_location="cpu", weights_only=True)
    positional_features = torch.as_tensor(np.load(base_artifacts_dir / "positional_features.npy"), dtype=torch.float32)
    sequence_features = torch.as_tensor(np.load(base_artifacts_dir / "sequence_features.npy"), dtype=torch.float32)
    group_ids, group_names = load_chromosome_groups(
        base_artifacts_dir,
        len(cpg_sites),
        cpg_sites=cpg_sites,
        annotation_path=args.annotation_path,
    )
    return edge_index, edge_type, positional_features, sequence_features, group_ids, group_names


def make_model(args, cpg_sites, graph_dir, device):
    edge_index, edge_type, pos, seq, group_ids, group_names = load_static_tensors(args, graph_dir, cpg_sites)
    
    # Load num_relations from metadata if available
    num_relations = 3
    metadata_path = Path(graph_dir) / "graph_metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
            num_relations = metadata.get("num_relations", 3)
            
    return MultiRelationChromosomeAgeModel(
        num_nodes=len(cpg_sites),
        positional_dim=pos.shape[1],
        sequence_dim=seq.shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        edge_index=edge_index,
        edge_type=edge_type,
        positional_features=pos,
        sequence_features=seq,
        group_ids=group_ids,
        group_names=group_names,
        group_head_dim=args.group_head_dim,
        graph_residual_scale_init=args.graph_residual_scale_init,
        num_relations=num_relations,
        use_fast_rgcn=args.rgcn_fast,
    ).to(device)


def make_dataset(args, sample_ids, sample_metadata, cpg_sites, graph_dir, max_samples=None):
    return MultiRelationGraphDataset(
        sample_ids,
        sample_metadata,
        cpg_sites,
        args.data_root,
        args.artifacts_dir,
        graph_dir,
        max_samples=max_samples,
    )


def validate_sanity_graph(edge_index, edge_type, num_nodes):
    if edge_index.shape[0] != 2:
        raise AssertionError(f"edge_index must have shape [2, num_edges], got {edge_index.shape}")
    if edge_type.shape[0] != edge_index.shape[1]:
        raise AssertionError("edge_type length must match edge_index columns")
    if edge_index.shape[1] == 0:
        raise AssertionError("graph has no edges")
    if edge_index.min() < 0 or edge_index.max() >= num_nodes:
        raise AssertionError("edge_index contains node ids outside the valid range")
    if np.any(edge_index[0] == edge_index[1]):
        raise AssertionError("edge_index contains self-loops")

    relation_ids = set(edge_type.tolist())
    # The number of relations depends on relation_mode
    # We just check that they are continuous from 0
    if relation_ids != set(range(len(relation_ids))):
         raise AssertionError(f"edge_type must contain continuous relation ids from 0, got {sorted(relation_ids)}")

    if len(relation_ids) > 1:
        relation_sets = []
        for relation_id in range(len(relation_ids)):
            rel_edges = edge_index[:, edge_type == relation_id]
            relation_sets.append(set(map(tuple, rel_edges.T.tolist())))
        
        # Check if any two relation sets are identical
        for i in range(len(relation_sets)):
            for j in range(i + 1, len(relation_sets)):
                if relation_sets[i] == relation_sets[j]:
                    raise AssertionError(f"relation edge subsets {i} and {j} should not be identical")


def run_sanity(args):
    seed_all(args.seed)
    cpg_sites = get_panel_3833(args.panel_path)
    splits, sample_metadata = load_split_info(args.split_json)
    graph_dir, edge_index, edge_type, _ = prepare_graph_artifacts(args, cpg_sites, splits, sample_metadata)
    validate_sanity_graph(edge_index, edge_type, len(cpg_sites))
    tensorboard_dir = Path(args.tensorboard_dir) if args.tensorboard_dir else graph_dir / "tensorboard" / "sanity_check"
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    logger.info("Sanity TensorBoard logs will be written to %s", tensorboard_dir)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_model(args, cpg_sites, graph_dir, device)
    dataset = make_dataset(args, splits["train"][: args.sanity_overfit_samples], sample_metadata, cpg_sites, graph_dir)
    loader = DataLoader(dataset, batch_size=min(args.sanity_overfit_samples, args.batch_size), shuffle=False)
    criterion = nn.MSELoss()

    batch = next(iter(loader)).to(device)
    with torch.no_grad():
        pred = model(batch)
    if pred.shape != (batch.num_graphs,):
        raise AssertionError(f"Expected output shape [{batch.num_graphs}], got {tuple(pred.shape)}")
    if torch.isnan(pred).any():
        raise AssertionError("forward pass produced NaN predictions")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    scheduler = make_scheduler(optimizer, args, total_epochs=args.sanity_epochs)
    initial_loss = evaluate_loss(model, loader, device)
    final_loss = initial_loss
    writer.add_scalar("loss/sanity_mse", initial_loss, 0)
    writer.add_scalar("optimizer/learning_rate", optimizer.param_groups[0]["lr"], 0)
    writer.add_scalar("model/graph_residual_scale", float(model.graph_residual_scale.detach().cpu()), 0)
    writer.flush()
    try:
        for epoch in range(1, args.sanity_epochs + 1):
            model.train()
            for batch in loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                pred = model(batch)
                loss = criterion(pred, batch.y.view(-1))
                loss.backward()
                
                # Grad norm logging for sanity too
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
            epoch_loss = evaluate_loss(model, loader, device)
            final_loss = epoch_loss
            step_scheduler(scheduler, args.scheduler_type, epoch_loss)
            learning_rate = optimizer.param_groups[0]["lr"]
            current_scale = float(model.graph_residual_scale.detach().cpu())
            
            writer.add_scalar("loss/sanity_mse", epoch_loss, epoch)
            writer.add_scalar("optimizer/learning_rate", learning_rate, epoch)
            writer.add_scalar("model/graph_residual_scale", current_scale, epoch)
            writer.flush()
            if epoch == 1 or epoch % args.log_every_steps == 0 or epoch == args.sanity_epochs:
                logger.info(
                    "sanity_epoch=%d loss=%.4f lr=%e scale=%.6f",
                    epoch,
                    epoch_loss,
                    learning_rate,
                    current_scale,
                )

        if final_loss is None or initial_loss is None or not final_loss < initial_loss:
            raise AssertionError(f"Sanity loss did not decrease: {initial_loss} -> {final_loss}")

        model.eval()
        y_true = []
        y_pred = []
        sample_ids = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                pred = model(batch)
                y_pred.extend(pred.detach().cpu().numpy().tolist())
                y_true.extend(batch.y.view(-1).detach().cpu().numpy().tolist())
                sample_ids.extend(batch.sample_id)

        y_true = np.asarray(y_true, dtype=np.float32)
        y_pred = np.asarray(y_pred, dtype=np.float32)
        abs_error = np.abs(y_pred - y_true)
        summary = {
            "initial_sanity_mse": initial_loss,
            "final_sanity_mse": final_loss,
            "final_all_samples_mse": float(np.mean((y_pred - y_true) ** 2)),
            "final_all_samples_mae": float(np.mean(abs_error)),
            "final_all_samples_max_abs_error": float(np.max(abs_error)),
            "num_samples": int(len(y_true)),
            "tensorboard_dir": str(tensorboard_dir),
            "predictions": [
                {
                    "sample_id": sample_id,
                    "y_true": float(true),
                    "y_pred": float(pred),
                    "abs_error": float(error),
                }
                for sample_id, true, pred, error in zip(sample_ids, y_true, y_pred, abs_error)
            ],
        }
        with open(graph_dir / "sanity_predictions.json", "w") as handle:
            json.dump(summary, handle, indent=2)

        final_step = args.sanity_epochs
        writer.add_scalar("metrics/final_all_samples_mse", summary["final_all_samples_mse"], final_step)
        writer.add_scalar("metrics/final_all_samples_mae", summary["final_all_samples_mae"], final_step)
        writer.add_scalar("metrics/final_all_samples_max_abs_error", summary["final_all_samples_max_abs_error"], final_step)
        writer.add_text("sanity/predictions_json", json.dumps(summary["predictions"], indent=2), final_step)
        writer.flush()

        logger.info(
            "Sanity check passed: mse %.4f -> %.4f, all_sample_mse=%.4f, mae=%.4f, max_abs_error=%.4f",
            initial_loss,
            final_loss,
            summary["final_all_samples_mse"],
            summary["final_all_samples_mae"],
            summary["final_all_samples_max_abs_error"],
        )
    finally:
        writer.close()


def evaluate_loss(model, loader, device):
    model.eval()
    losses = []
    criterion = nn.MSELoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            losses.append(float(criterion(pred, batch.y.view(-1)).detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def make_scheduler(optimizer, args, total_epochs):
    if args.scheduler_type == "none":
        return None
    if args.scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=args.min_learning_rate,
        )
    if args.scheduler_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=args.scheduler_patience,
            min_lr=args.min_learning_rate,
        )
    raise ValueError(f"Unsupported scheduler_type: {args.scheduler_type}")


def step_scheduler(scheduler, scheduler_type, metric):
    if scheduler is None:
        return
    if scheduler_type == "plateau":
        scheduler.step(metric)
    else:
        scheduler.step()


def train(args):
    seed_all(args.seed)
    cpg_sites = get_panel_3833(args.panel_path)
    splits, sample_metadata = load_split_info(args.split_json)
    graph_dir, _, _, _ = prepare_graph_artifacts(args, cpg_sites, splits, sample_metadata)
    models_dir = graph_dir / "models"
    models_dir.mkdir(exist_ok=True)

    tensorboard_dir = Path(args.tensorboard_dir) if args.tensorboard_dir else graph_dir / "tensorboard"
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_model(args, cpg_sites, graph_dir, device)

    train_ids = list(splits["train"])
    val_ids = list(splits.get("val", train_ids[: max(1, int(len(train_ids) * args.val_fraction))]))
    train_ds = make_dataset(args, train_ids, sample_metadata, cpg_sites, graph_dir, max_samples=args.max_train_samples)
    val_ds = make_dataset(args, val_ids, sample_metadata, cpg_sites, graph_dir, max_samples=args.max_val_samples)
    train_loader = DataLoader(
        train_ds, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        pin_memory=True if torch.cuda.is_available() else False
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers, 
        pin_memory=True if torch.cuda.is_available() else False
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args, total_epochs=args.epochs)
    criterion = nn.MSELoss()

    checkpoint_path = models_dir / "gnn_age_chromosome_rgcn.pt"
    start_epoch = 1
    best_val = float("inf")
    history = []

    if checkpoint_path.exists() and not getattr(args, "no_resume", False):
        logger.info("Found checkpoint at %s, resuming.", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint and scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint.get("epoch", 1) + 1
        best_val = checkpoint.get("best_val", float("inf"))
        history = checkpoint.get("history", [])
        logger.info("Resuming from epoch %d with best_val %.4f", start_epoch, best_val)
    else:
        logger.info("Starting training from scratch.")

    accum_steps = getattr(args, "grad_accumulation_steps", 1)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_losses = []
        epoch_grad_norms = []
        epoch_scale_grads = []
        
        optimizer.zero_grad()
        for i, batch in enumerate(train_loader):
            batch = batch.to(device)
            pred = model(batch)
            loss = criterion(pred, batch.y.view(-1))
            
            # Scale loss to average over gradient accumulation steps
            loss_scaled = loss / accum_steps
            loss_scaled.backward()
            
            train_losses.append(float(loss.detach().cpu()))
            
            # Perform optimization step at the end of an accumulation cycle
            if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
                # Capture scale gradient before clipping and multiply back by accum_steps for unscaled logging
                if model.graph_residual_scale.grad is not None:
                    epoch_scale_grads.append(float(model.graph_residual_scale.grad.detach().cpu()) * accum_steps)
                
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                epoch_grad_norms.append(float(grad_norm))
                
                optimizer.step()
                optimizer.zero_grad()

        train_mse = float(np.mean(train_losses)) if train_losses else float("nan")
        avg_grad_norm = float(np.mean(epoch_grad_norms)) if epoch_grad_norms else 0.0
        avg_scale_grad = float(np.mean(epoch_scale_grads)) if epoch_scale_grads else 0.0
        
        val_mse = evaluate_loss(model, val_loader, device)
        step_scheduler(scheduler, args.scheduler_type, val_mse)
        learning_rate = optimizer.param_groups[0]["lr"]
        
        current_scale = float(model.graph_residual_scale.detach().cpu())
        history.append({
            "epoch": epoch, 
            "train_mse": train_mse, 
            "val_mse": val_mse,
            "lr": learning_rate,
            "graph_residual_scale": current_scale,
            "avg_grad_norm": avg_grad_norm,
            "avg_scale_grad": avg_scale_grad
        })
        
        writer.add_scalar("loss/train_mse", train_mse, epoch)
        writer.add_scalar("loss/val_mse", val_mse, epoch)
        writer.add_scalar("optimizer/learning_rate", learning_rate, epoch)
        writer.add_scalar("model/graph_residual_scale", current_scale, epoch)
        writer.add_scalar("model/avg_grad_norm", avg_grad_norm, epoch)
        writer.add_scalar("model/avg_scale_grad", avg_scale_grad, epoch)
        
        logger.info(
            "epoch=%d train_mse=%.4f val_mse=%.4f lr=%e scale=%.6f scale_grad=%e grad_norm=%.4f", 
            epoch, train_mse, val_mse, learning_rate, current_scale, avg_scale_grad, avg_grad_norm
        )

        if val_mse < best_val:
            best_val = val_mse
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "epoch": epoch,
                    "best_val": best_val,
                    "history": history,
                    "num_nodes": len(cpg_sites),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "group_head_dim": args.group_head_dim,
                    "experiment_name": args.experiment_name,
                    "relation_mode": args.relation_mode,
                    "graph_residual_scale": float(model.graph_residual_scale.detach().cpu()),
                    "conv_type": "rgcn_fast" if args.rgcn_fast else "rgcn",
                },
                checkpoint_path,
            )

    writer.close()
    with open(graph_dir / "training_history.json", "w") as handle:
        json.dump(history, handle, indent=2)


def evaluate(args):
    cpg_sites = get_panel_3833(args.panel_path)
    splits, sample_metadata = load_split_info(args.split_json)
    graph_dir = Path(args.experiment_dir) if args.experiment_dir else experiment_dir(args)
    checkpoint_path = Path(args.checkpoint_path) if args.checkpoint_path else graph_dir / "models" / "gnn_age_chromosome_rgcn.pt"

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_model(args, cpg_sites, graph_dir, device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_ds = make_dataset(
        args,
        splits["test"],
        sample_metadata,
        cpg_sites,
        graph_dir,
        max_samples=args.max_test_samples,
    )
    test_loader = DataLoader(
        test_ds, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers, 
        pin_memory=True if torch.cuda.is_available() else False
    )
    y_true = []
    y_pred = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            pred = model(batch)
            y_pred.extend(pred.detach().cpu().numpy().tolist())
            y_true.extend(batch.y.view(-1).detach().cpu().numpy().tolist())

    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    mse = float(np.mean((y_pred - y_true) ** 2))
    
    # Calculate R2 and Pearson
    r2 = float(r2_score(y_true, y_pred))
    pearson, _ = pearsonr(y_true, y_pred)
    pearson = float(pearson)
    
    metrics = {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(y_pred - y_true))),
        "r2": r2,
        "pearson": pearson,
        "num_test_samples": int(len(y_true)),
    }
    
    # Add info from checkpoint
    if "epoch" in checkpoint:
        metrics["best_epoch"] = checkpoint["epoch"]
    if "relation_mode" in checkpoint:
        metrics["relation_mode"] = checkpoint["relation_mode"]
    if "graph_residual_scale" in checkpoint:
        metrics["final_graph_residual_scale"] = checkpoint["graph_residual_scale"]

    eval_dir = Path(args.eval_dir) if args.eval_dir else graph_dir
    metrics_dir = eval_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "gnn_age_chromosome_rgcn.json", "w") as handle:
        json.dump(metrics, handle, indent=2)
    
    # Also save a top-level summary.json
    summary = {
        "experiment_name": args.experiment_name,
        "metrics": metrics,
        "config": vars(args)
    }
    with open(eval_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    np.save(metrics_dir / "gnn_age_chromosome_rgcn_predictions.npy", np.column_stack([y_true, y_pred]))
    logger.info("Evaluation metrics: %s", metrics)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to a JSON config.")
    parser.add_argument("--mode", choices=["train", "evaluate"], default="train")
    parser.add_argument("--eval-dir", default=None, help="Directory to save evaluation results.")
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--relation-mode", choices=["functional_only", "functional_chromosome", "all"], default="all")
    parser.add_argument("--experiment-name", default="exp8_multirel_chromosome_rgcn")
    parser.add_argument("--experiment-dir", default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--artifacts-dir", default="/workspace/epiwatch_code/artifacts/gnn/panel3833")
    parser.add_argument("--data-root", default="/workspace/data/computage_bench")
    parser.add_argument("--panel-path", default="/workspace/data/CpG_sites_names.tsv")
    parser.add_argument("--split-json", default="/workspace/data/computage_bench/balanced_train_test_split.json")
    parser.add_argument("--annotation-path", default="/workspace/data/humanmethylation450_15017482_v1-2.csv")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--group-head-dim", type=int, default=8)
    parser.add_argument("--graph-residual-scale-init", type=float, default=0.001)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--graph-max-train-samples", type=int, default=None)
    parser.add_argument("--sanity-graph-samples", type=int, default=64)
    parser.add_argument("--sanity-overfit-samples", type=int, default=8)
    parser.add_argument("--sanity-epochs", type=int, default=20)
    parser.add_argument("--tensorboard-dir", default=None)
    parser.add_argument("--log-every-steps", type=int, default=10)
    parser.add_argument("--scheduler-patience", type=int, default=5)
    parser.add_argument("--scheduler-type", choices=["plateau", "cosine", "none"], default="plateau")
    parser.add_argument("--min-learning-rate", type=float, default=1e-8)
    parser.add_argument("--corr-threshold", type=float, default=0.70)
    parser.add_argument("--same-chrom-corr-threshold", type=float, default=0.68)
    parser.add_argument("--local-corr-threshold", type=float, default=0.66)
    parser.add_argument("--local-distance-bp", type=int, default=100_000)
    parser.add_argument("--rgcn-fast", action="store_true")
    parser.add_argument("--grad-accumulation-steps", type=int, default=1, help="Number of steps to accumulate gradients.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and start from scratch.")
    return parser


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, remaining = config_parser.parse_known_args()

    parser = build_parser()
    if config_args.config:
        with open(config_args.config, "r") as handle:
            config = json.load(handle)
        valid_keys = {action.dest for action in parser._actions}
        parser.set_defaults(**{key: value for key, value in config.items() if key in valid_keys})
    parser.set_defaults(config=config_args.config)
    return parser.parse_args(remaining)


def main():
    args = parse_args()
    if args.sanity_check:
        run_sanity(args)
    elif args.mode == "evaluate":
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
