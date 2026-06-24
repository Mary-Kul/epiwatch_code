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

    logger.info("Computing Pearson correlation matrix for %s CpG sites", x.shape[1])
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
    edge_mask = (
        (abs_corr > config.corr_threshold)
        | (same_chrom & (abs_corr > config.same_chrom_corr_threshold))
        | (local & (abs_corr > config.local_corr_threshold))
    )
    np.fill_diagonal(edge_mask, False)

    src, dst = np.nonzero(edge_mask)
    same_gene = (gene[src] != "") & (gene[src] == gene[dst])
    edge_attr = np.column_stack(
        [
            corr[src, dst],
            same_chrom[src, dst].astype(np.float32),
            same_gene.astype(np.float32),
        ]
    ).astype(np.float32)
    edge_index = np.vstack([src, dst]).astype(np.int64)

    metadata = {
        "num_nodes": int(x.shape[1]),
        "num_train_samples": int(x.shape[0]),
        "num_edges": int(edge_index.shape[1]),
        "thresholds": {
            "corr_threshold": config.corr_threshold,
            "same_chrom_corr_threshold": config.same_chrom_corr_threshold,
            "local_corr_threshold": config.local_corr_threshold,
            "local_distance_bp": config.local_distance_bp,
        },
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

