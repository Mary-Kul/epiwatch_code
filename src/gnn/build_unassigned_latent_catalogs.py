import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering

from src.data_loading import build_xy, load_split_info
from src.feature_sets import get_panel_3833
from src.gnn.catalogs import (
    ExpertCatalog,
    create_expert_catalog,
    load_expert_catalog,
    save_expert_catalog,
)
from src.gnn.checkpointing import load_checkpoint_v2
from src.gnn.dataset import MethylationGraphDataset, require_torch
from src.gnn.model import SequenceGraphAgeModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def canonicalize_partition_labels(
    raw_labels: np.ndarray, unassigned_indices: np.ndarray
) -> np.ndarray:
    """
    Re-index partition cluster labels 0..K-1 such that:
    cluster 0 has the smallest minimum CpG panel index,
    cluster 1 has the second smallest minimum CpG panel index, etc.
    """
    unique_clusters = np.unique(raw_labels)
    cluster_min_idx = {}
    for c in unique_clusters:
        c_cpgs = unassigned_indices[raw_labels == c]
        cluster_min_idx[c] = int(np.min(c_cpgs))

    sorted_clusters = sorted(unique_clusters, key=lambda c: cluster_min_idx[c])
    label_remap = {old_c: new_c for new_c, old_c in enumerate(sorted_clusters)}

    return np.array([label_remap[c] for c in raw_labels], dtype=np.int64)


def parse_chrom_to_numeric(chrom_str: str) -> int:
    """Parse chromosome string into numeric order for sorting."""
    c = str(chrom_str).lower().replace("chr", "").strip()
    if c == "x":
        return 23
    if c == "y":
        return 24
    if c in {"m", "mt"}:
        return 25
    try:
        return int(c)
    except ValueError:
        return 99


def resolve_exp11b_artifacts(
    frozen_dir: Path, artifacts_dir: Path
) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    """Locate Exp11b model checkpoint and edge_index.pt files."""
    manifest_path = frozen_dir / "FROZEN_MANIFEST.json"
    source_dir = None
    if manifest_path.exists():
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        src_rel = manifest.get("source_experiment", "")
        if src_rel:
            src_path = Path("/workspace/epiwatch_code") / src_rel
            if src_path.exists():
                source_dir = src_path

    ckpt_path = None
    for candidate_dir in [frozen_dir, source_dir, artifacts_dir]:
        if candidate_dir is None:
            continue
        p1 = candidate_dir / "models" / "gnn_age_flat.pt"
        if p1.exists():
            ckpt_path = p1
            break
        p2 = candidate_dir / "gnn_age_flat.pt"
        if p2.exists():
            ckpt_path = p2
            break

    edge_index_path = None
    for candidate_dir in [source_dir, frozen_dir, artifacts_dir]:
        if candidate_dir is None:
            continue
        p = candidate_dir / "edge_index.pt"
        if p.exists():
            edge_index_path = p
            break

    return ckpt_path, edge_index_path, source_dir


def build_genomic_position_partitions(
    unassigned_indices: np.ndarray,
    annotations_path: Path,
    k_clusters: int = 16,
) -> np.ndarray:
    """Build K exclusive partitions based on genomic coordinates (chr & pos)."""
    logger.info("Building genomic position partitions...")
    annotations = pd.read_parquet(annotations_path)
    unassigned_ann = annotations.iloc[unassigned_indices].copy()

    unassigned_ann["chrom_num"] = unassigned_ann["chrom"].apply(parse_chrom_to_numeric)
    unassigned_ann["pos_val"] = unassigned_ann["pos"].astype(np.int64)

    # Sort by (chrom_num, pos)
    sorted_order = unassigned_ann.sort_values(
        by=["chrom_num", "pos_val"]
    ).index.to_numpy()

    # Map back to unassigned array indices
    idx_map = {orig_idx: pos_in_unassigned for pos_in_unassigned, orig_idx in enumerate(unassigned_indices)}
    sorted_unassigned_pos = np.array([idx_map[idx] for idx in sorted_order])

    # Quantile/equal binning along genomic order
    bins = np.array_split(sorted_unassigned_pos, k_clusters)
    raw_labels = np.zeros(len(unassigned_indices), dtype=np.int64)

    for cluster_id, cpg_pos_list in enumerate(bins):
        raw_labels[cpg_pos_list] = cluster_id

    return canonicalize_partition_labels(raw_labels, unassigned_indices)


def build_train_correlation_partitions(
    unassigned_indices: np.ndarray,
    train_sample_ids: List[str],
    sample_metadata: Dict,
    cpg_sites: List[str],
    data_root: str,
    artifacts_dir: Path,
    k_clusters: int = 16,
) -> np.ndarray:
    """Build K partitions via average linkage on precomputed 1-|r| correlation."""
    logger.info("Building train methylation correlation partitions...")
    X_train, _, _, _ = build_xy(
        train_sample_ids, sample_metadata, cpg_sites, data_root
    )

    impute_path = artifacts_dir / "methylation_impute.npy"
    if impute_path.exists():
        impute_values = np.load(impute_path)
        X_train = np.where(np.isnan(X_train), impute_values[None, :], X_train)
    else:
        # Fallback to column means
        col_means = np.nanmean(X_train, axis=0)
        X_train = np.where(np.isnan(X_train), col_means[None, :], X_train)

    X_unassigned = X_train[:, unassigned_indices].astype(np.float32)

    # Compute correlation matrix
    corr_matrix = np.corrcoef(X_unassigned, rowvar=False)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

    # Distance matrix D = 1 - |r|
    dist_matrix = np.clip(1.0 - np.abs(corr_matrix), 0.0, 2.0)
    np.fill_diagonal(dist_matrix, 0.0)

    model = AgglomerativeClustering(
        n_clusters=k_clusters, metric="precomputed", linkage="average"
    )
    raw_labels = model.fit_predict(dist_matrix)

    return canonicalize_partition_labels(raw_labels, unassigned_indices)


def build_exp11b_subgraph_spectral_partitions(
    unassigned_indices: np.ndarray,
    edge_index_path: Path,
    k_clusters: int = 16,
    seed: int = 0,
) -> np.ndarray:
    """Build K partitions via induced subgraph spectral clustering."""
    torch, _ = require_torch()
    logger.info("Building Exp11b induced subgraph spectral partitions...")

    edge_index = torch.load(edge_index_path, map_location="cpu").numpy()
    num_unassigned = len(unassigned_indices)

    unassigned_set = set(unassigned_indices)
    cpg_to_local = {cpg_idx: local_idx for local_idx, cpg_idx in enumerate(unassigned_indices)}

    # Induce subgraph edges
    src, dst = edge_index[0], edge_index[1]
    mask = np.isin(src, unassigned_indices) & np.isin(dst, unassigned_indices)

    sub_src = src[mask]
    sub_dst = dst[mask]

    adj = np.zeros((num_unassigned, num_unassigned), dtype=np.float32)
    for u, v in zip(sub_src, sub_dst):
        lu = cpg_to_local[u]
        lv = cpg_to_local[v]
        adj[lu, lv] = 1.0
        adj[lv, lu] = 1.0

    # Ensure non-empty diagonal for stability
    np.fill_diagonal(adj, 1.0)

    clustering = SpectralClustering(
        n_clusters=k_clusters,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=seed,
        n_init=10,
    )
    raw_labels = clustering.fit_predict(adj)

    return canonicalize_partition_labels(raw_labels, unassigned_indices)


def build_exp11b_embeddings_kmeans_partitions(
    unassigned_indices: np.ndarray,
    ckpt_path: Path,
    train_sample_ids: List[str],
    sample_metadata: Dict,
    cpg_sites: List[str],
    data_root: str,
    artifacts_dir: Path,
    k_clusters: int = 16,
    seed: int = 0,
    device_str: Optional[str] = None,
    graph_artifacts_dir: Optional[Path] = None,
    batch_size: int = 1,
) -> np.ndarray:
    """Build K partitions via mean train GNN embeddings before node_head + KMeans."""
    torch, _ = require_torch()
    from torch_geometric.loader import DataLoader

    logger.info("Building Exp11b embeddings + KMeans partitions...")
    checkpoint = load_checkpoint_v2(ckpt_path, map_location="cpu")

    num_nodes = checkpoint.get("num_nodes", len(cpg_sites))
    hidden_dim = checkpoint.get("hidden_dim", 16)
    conv_type = checkpoint.get("conv_type", "gcn")
    dropout = checkpoint.get("dropout", 0.2)
    graph_dir = Path(graph_artifacts_dir or artifacts_dir)

    graph_ds = MethylationGraphDataset(
        train_sample_ids,
        sample_metadata,
        cpg_sites,
        data_root,
        artifacts_dir,
        graph_artifacts_dir=str(graph_dir),
    )
    # Keep batch_size=1 and CPU by default to avoid contending with GPU training.
    loader = DataLoader(graph_ds, batch_size=batch_size, shuffle=False)

    model = SequenceGraphAgeModel(
        num_nodes=num_nodes,
        positional_dim=graph_ds.positional_features.shape[1],
        sequence_dim=graph_ds.sequence_features.shape[1],
        hidden_dim=hidden_dim,
        conv_type=conv_type,
        dropout=dropout,
        edge_index=graph_ds.edge_index,
        positional_features=graph_ds.positional_features,
        sequence_features=graph_ds.sequence_features,
        pooling_mode="flat",
        readout_mode="flat",
    )

    state_dict = {
        k: v for k, v in checkpoint["model_state_dict"].items() if not k.startswith("static_")
    }
    model.load_state_dict(state_dict)

    device = torch.device(device_str or "cpu")
    model.to(device)
    model.eval()

    # Running mean of per-sample node embeddings to avoid storing all activations.
    emb_sum = np.zeros((num_nodes, hidden_dim), dtype=np.float64)
    n_seen = 0
    captured = {}

    def hook_fn(module, inp, output):
        captured["act"] = output.detach().cpu().numpy()

    hook_handle = model.conv.register_forward_hook(hook_fn)

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            _ = model(batch)
            act = captured["act"]
            bsz = int(getattr(batch, "num_graphs", 1))
            act = act.reshape(bsz, num_nodes, hidden_dim)
            emb_sum += act.sum(axis=0)
            n_seen += bsz
            if n_seen % 200 == 0:
                logger.info("Embeddings progress: %d / %d samples", n_seen, len(train_sample_ids))

    hook_handle.remove()
    mean_embeddings = (emb_sum / max(n_seen, 1)).astype(np.float32)
    unassigned_embeddings = mean_embeddings[unassigned_indices]

    kmeans = KMeans(n_clusters=k_clusters, random_state=seed, n_init=10)
    raw_labels = kmeans.fit_predict(unassigned_embeddings)

    return canonicalize_partition_labels(raw_labels, unassigned_indices)


def export_latent_catalog(
    labels: np.ndarray,
    unassigned_indices: np.ndarray,
    cpg_sites: List[str],
    catalog_type: str,
    catalog_version: str,
    artifacts_dir: Path,
    method_name: str,
    metadata_extra: Optional[Dict] = None,
) -> Path:
    """Save an ExpertCatalog for K=16 latent partitions of unassigned CpGs."""
    k_clusters = len(np.unique(labels))
    num_cpgs = len(cpg_sites)

    expert_ids = [f"latent_part_{i:02d}" for i in range(k_clusters)]
    expert_names = [f"Latent Partition {i:02d}" for i in range(k_clusters)]

    membership_bool = np.zeros((k_clusters, num_cpgs), dtype=bool)
    for i, cpg_idx in enumerate(unassigned_indices):
        part_label = labels[i]
        membership_bool[part_label, cpg_idx] = True

    meta = {
        "method": method_name,
        "k_clusters": k_clusters,
        "num_unassigned_cpgs": len(unassigned_indices),
        "audit": {
            "partition_sizes": [
                int((labels == k).sum()) for k in range(k_clusters)
            ]
        },
    }
    if metadata_extra:
        meta.update(metadata_extra)

    catalog = create_expert_catalog(
        catalog_type=catalog_type,
        catalog_version=catalog_version,
        cpg_sites=cpg_sites,
        expert_ids=expert_ids,
        expert_names=expert_names,
        membership_bool=membership_bool,
        metadata=meta,
    )

    catalog_dir = artifacts_dir / "catalogs" / "latent" / catalog_version
    save_expert_catalog(catalog, catalog_dir)
    logger.info("Exported latent catalog '%s' to %s", catalog_version, catalog_dir)
    return catalog_dir


def build_unassigned_latent_catalogs(
    artifacts_dir: Union[str, Path] = "/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833",
    source_catalog_dir: Optional[Union[str, Path]] = None,
    split_json: str = "/workspace/data/computage_bench/gnn_e1e4_train_val_test_split.json",
    frozen_exp11b_dir: Optional[Union[str, Path]] = None,
    panel_path: str = "/workspace/data/CpG_sites_names.tsv",
    data_root: str = "/workspace/data/computage_bench",
    k_clusters: int = 16,
    seed: int = 0,
    methods: Optional[List[str]] = None,
) -> Dict[str, Path]:
    """Build and export E4 latent catalogs for unassigned CpGs."""
    artifacts_dir = Path(artifacts_dir)
    if source_catalog_dir is None:
        source_catalog_dir = artifacts_dir / "catalogs" / "go" / "go_bp_panel3833_v1"
    else:
        source_catalog_dir = Path(source_catalog_dir)

    if frozen_exp11b_dir is None:
        frozen_exp11b_dir = artifacts_dir / "experiments" / "_frozen_current_best_exp11b"
    else:
        frozen_exp11b_dir = Path(frozen_exp11b_dir)

    if cpg_sites_path := Path(panel_path):
        if cpg_sites_path.exists():
            cpg_sites = get_panel_3833(panel_path)
        else:
            cpg_sites = pd.read_parquet(artifacts_dir / "annotations.parquet")["cpg"].tolist()
    else:
        cpg_sites = pd.read_parquet(artifacts_dir / "annotations.parquet")["cpg"].tolist()

    source_catalog = load_expert_catalog(source_catalog_dir, cpg_sites=cpg_sites)
    unassigned_indices = source_catalog.unassigned_indices.numpy()

    logger.info(
        "Source GO catalog has %d unassigned CpGs out of %d total.",
        len(unassigned_indices),
        len(cpg_sites),
    )

    splits, sample_metadata = load_split_info(split_json)
    train_ids = splits["train"]

    annotations_path = artifacts_dir / "annotations.parquet"
    ckpt_path, edge_index_path, source_dir = resolve_exp11b_artifacts(
        frozen_exp11b_dir, artifacts_dir
    )

    active_methods = methods or ["genomic_position", "train_correlation", "subgraph_spectral", "exp11b_embeddings"]
    if "all" in active_methods:
        active_methods = ["genomic_position", "train_correlation", "subgraph_spectral", "exp11b_embeddings"]

    results: Dict[str, Path] = {}

    for method in active_methods:
        if method == "genomic_position":
            labels = build_genomic_position_partitions(
                unassigned_indices, annotations_path, k_clusters=k_clusters
            )
            version = f"unassigned_position_k{k_clusters}_panel3833_v1"
            cat_type = "latent_unassigned_position"
            p = export_latent_catalog(
                labels,
                unassigned_indices,
                cpg_sites,
                cat_type,
                version,
                artifacts_dir,
                method,
            )
            results[method] = p

        elif method in {"train_correlation", "correlation"}:
            labels = build_train_correlation_partitions(
                unassigned_indices,
                train_ids,
                sample_metadata,
                cpg_sites,
                data_root,
                artifacts_dir,
                k_clusters=k_clusters,
            )
            version = f"unassigned_correlation_k{k_clusters}_panel3833_v1"
            cat_type = "latent_unassigned_correlation"
            p = export_latent_catalog(
                labels,
                unassigned_indices,
                cpg_sites,
                cat_type,
                version,
                artifacts_dir,
                method,
            )
            results["train_correlation"] = p

        elif method in {"subgraph_spectral", "spectral"}:
            if edge_index_path is None or not edge_index_path.exists():
                raise FileNotFoundError(f"edge_index.pt not found for Exp11b in {frozen_exp11b_dir}")
            labels = build_exp11b_subgraph_spectral_partitions(
                unassigned_indices,
                edge_index_path,
                k_clusters=k_clusters,
                seed=seed,
            )
            version = f"unassigned_spectral_k{k_clusters}_panel3833_v1"
            cat_type = "latent_unassigned_spectral"
            p = export_latent_catalog(
                labels,
                unassigned_indices,
                cpg_sites,
                cat_type,
                version,
                artifacts_dir,
                method,
            )
            results["subgraph_spectral"] = p

        elif method in {"exp11b_embeddings", "embeddings"}:
            if ckpt_path is None or not ckpt_path.exists():
                raise FileNotFoundError(f"gnn_age_flat.pt checkpoint not found for Exp11b in {frozen_exp11b_dir}")
            labels = build_exp11b_embeddings_kmeans_partitions(
                unassigned_indices,
                ckpt_path,
                train_ids,
                sample_metadata,
                cpg_sites,
                data_root,
                artifacts_dir,
                k_clusters=k_clusters,
                seed=seed,
                device_str="cpu",
                graph_artifacts_dir=frozen_exp11b_dir,
                batch_size=1,
            )
            version = f"unassigned_embeddings_k{k_clusters}_panel3833_v1"
            cat_type = "latent_unassigned_embeddings"
            p = export_latent_catalog(
                labels,
                unassigned_indices,
                cpg_sites,
                cat_type,
                version,
                artifacts_dir,
                method,
            )
            results["exp11b_embeddings"] = p

    return results


def main():
    parser = argparse.ArgumentParser(description="Build E4 latent partition catalogs.")
    parser.add_argument(
        "--artifacts-dir",
        default="/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833",
        help="Path to panel artifacts directory",
    )
    parser.add_argument(
        "--source-catalog-dir",
        default=None,
        help="Source GO catalog directory containing unassigned indices",
    )
    parser.add_argument(
        "--split-json",
        default="/workspace/data/computage_bench/gnn_e1e4_train_val_test_split.json",
        help="Path to split JSON file",
    )
    parser.add_argument(
        "--frozen-exp11b-dir",
        default=None,
        help="Path to frozen Exp11b directory",
    )
    parser.add_argument(
        "--panel-path",
        default="/workspace/data/CpG_sites_names.tsv",
        help="Path to CpG site names TSV",
    )
    parser.add_argument(
        "--data-root",
        default="/workspace/data/computage_bench",
        help="Root path to dataset parquets",
    )
    parser.add_argument("--k-clusters", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        help="Methods to run: genomic_position, train_correlation, subgraph_spectral, exp11b_embeddings, or all",
    )

    args = parser.parse_args()
    build_unassigned_latent_catalogs(
        artifacts_dir=args.artifacts_dir,
        source_catalog_dir=args.source_catalog_dir,
        split_json=args.split_json,
        frozen_exp11b_dir=args.frozen_exp11b_dir,
        panel_path=args.panel_path,
        data_root=args.data_root,
        k_clusters=args.k_clusters,
        seed=args.seed,
        methods=args.methods,
    )


if __name__ == "__main__":
    main()
