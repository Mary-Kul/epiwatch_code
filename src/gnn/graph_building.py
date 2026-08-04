import json
import logging
from pathlib import Path

import numpy as np

from src.gnn.config import GraphConfig

logger = logging.getLogger(__name__)


def compute_impute_values(x_train):
    values = np.nanmean(x_train, axis=0).astype(np.float32)
    return np.nan_to_num(values, nan=0.0)


def impute_matrix(x, impute_values):
    return np.where(np.isnan(x), impute_values[None, :], x).astype(np.float32)


def build_comethylation_graph(x_train, annotations, config=None):
    config = config or GraphConfig()
    impute_values = compute_impute_values(x_train)
    x = impute_matrix(x_train, impute_values)

    num_nodes = x.shape[1]
    logger.info("Computing Pearson correlation matrix for %s CpG sites", num_nodes)
    corr = np.corrcoef(x, rowvar=False).astype(np.float32)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)

    chrom = annotations["chrom"].fillna("").astype(str).to_numpy()
    pos = annotations["pos"].to_numpy(dtype=float)

    # Multi-gene support: extract all genes from UCSC_RefGene_Name
    gene_raw = annotations["gene"].fillna("").astype(str).to_numpy()
    genes_per_node = [set(filter(None, [g_item.strip() for g_item in g_str.split(";")])) for g_str in gene_raw]

    same_chrom = (chrom[:, None] != "") & (chrom[None, :] != "") & (chrom[:, None] == chrom[None, :])
    genomic_distance = np.abs(pos[:, None] - pos[None, :])
    local = same_chrom & np.isfinite(genomic_distance) & (genomic_distance < config.local_distance_bp)

    # Pre-calculate same_gene matrix for OR-logic
    same_gene_matrix = np.zeros((num_nodes, num_nodes), dtype=bool)
    for i in range(num_nodes):
        if not genes_per_node[i]:
            continue
        for j in range(i + 1, num_nodes):
            if genes_per_node[i] & genes_per_node[j]:
                same_gene_matrix[i, j] = same_gene_matrix[j, i] = True

    abs_corr = np.abs(corr)

    # Branch masks
    mask_c = abs_corr > config.corr_threshold
    mask_chr = same_chrom & (abs_corr > config.same_chrom_corr_threshold)
    mask_local = local & (abs_corr > config.local_corr_threshold)
    mask_gene = same_gene_matrix & (abs_corr > config.same_gene_corr_threshold)

    # Combine based on edge_mode
    mode = config.edge_mode
    if mode == "all":
        edge_mask = mask_c | mask_chr | mask_local
    elif mode == "functional_only":
        edge_mask = mask_c
    elif mode == "functional_chromosome":
        edge_mask = mask_c | mask_chr
    elif mode == "functional_gene":
        edge_mask = mask_c | mask_gene
    elif mode == "gene_chromosome":
        edge_mask = mask_gene | mask_chr
    else:
        logger.warning(f"Unknown edge_mode '{mode}', falling back to 'all'")
        edge_mask = mask_c | mask_chr | mask_local

    np.fill_diagonal(edge_mask, False)

    src, dst = np.nonzero(edge_mask)

    # same_gene_first for edge_attr (legacy compatibility)
    gene_first = annotations["gene_first"].fillna("").astype(str).to_numpy()
    same_gene_first = (gene_first[src] != "") & (gene_first[src] == gene_first[dst])

    edge_attr = np.column_stack(
        [
            corr[src, dst],
            same_chrom[src, dst].astype(np.float32),
            same_gene_first.astype(np.float32),
        ]
    ).astype(np.float32)
    edge_index = np.vstack([src, dst]).astype(np.int64)

    metadata = {
        "num_nodes": int(num_nodes),
        "num_train_samples": int(x.shape[0]),
        "num_edges": int(edge_index.shape[1]),
        "edge_mode": mode,
        "thresholds": {
            "corr_threshold": config.corr_threshold,
            "same_chrom_corr_threshold": config.same_chrom_corr_threshold,
            "local_corr_threshold": config.local_corr_threshold,
            "same_gene_corr_threshold": config.same_gene_corr_threshold,
            "local_distance_bp": config.local_distance_bp,
        },
        "branch_counts": {
            "functional": int(mask_c.sum()),
            "chromosome": int(mask_chr.sum()),
            "local": int(mask_local.sum()),
            "gene": int(mask_gene.sum()),
        },
        "num_multi_gene_cpgs": int(sum(1 for g in genes_per_node if len(g) > 1)),
        "edge_attr_names": ["pearson_r", "same_chrom", "same_gene"],
    }
    return edge_index, edge_attr, impute_values, metadata


def save_graph_artifacts(output_dir, edge_index, edge_attr, impute_values, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required to save graph .pt artifacts.") from exc

    torch.save(torch.as_tensor(edge_index, dtype=torch.long), output_dir / "edge_index.pt")
    torch.save(torch.as_tensor(edge_attr, dtype=torch.float32), output_dir / "edge_attr.pt")
    np.save(output_dir / "methylation_impute.npy", impute_values.astype(np.float32))
    with open(output_dir / "graph_metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)

