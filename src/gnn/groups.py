from pathlib import Path

import pandas as pd
import torch

from src.gnn.manifest import load_panel_annotations


def _chrom_sort_key(chrom):
    if chrom == "X":
        return 23
    if chrom == "Y":
        return 24
    if chrom in {"M", "MT"}:
        return 25
    return int(chrom)


def load_chromosome_groups(artifacts_dir, num_nodes, cpg_sites=None, annotation_path=None):
    annotations = load_annotations(artifacts_dir, cpg_sites=cpg_sites, annotation_path=annotation_path)
    if len(annotations) != num_nodes:
        raise ValueError(
            f"Annotation row count ({len(annotations)}) does not match num_nodes ({num_nodes})."
        )
    if "chrom" not in annotations:
        raise ValueError("annotations must contain a 'chrom' column for chromosome pooling.")

    chrom = annotations["chrom"].fillna("").astype(str)
    chrom_names = sorted([name for name in chrom.unique() if name], key=_chrom_sort_key)
    if not chrom_names:
        raise ValueError(f"No chromosome annotations found in {annotations_path}")

    chrom_to_id = {name: idx for idx, name in enumerate(chrom_names)}
    group_ids = torch.as_tensor([chrom_to_id.get(name, -1) for name in chrom], dtype=torch.long)
    if (group_ids < 0).any():
        missing = int((group_ids < 0).sum().item())
        raise ValueError(f"Cannot chromosome-pool {missing} CpGs without chromosome annotations.")

    return group_ids, chrom_names


def load_gene_hub_groups(
    artifacts_dir,
    num_nodes,
    cpg_sites=None,
    annotation_path=None,
    min_cpgs=2,
    group_names=None,
):
    annotations = load_annotations(artifacts_dir, cpg_sites=cpg_sites, annotation_path=annotation_path)
    if len(annotations) != num_nodes:
        raise ValueError(
            f"Annotation row count ({len(annotations)}) does not match num_nodes ({num_nodes})."
        )
    if "gene_first" not in annotations:
        raise ValueError("annotations.parquet must contain a 'gene_first' column for gene hub pooling.")

    genes = annotations["gene_first"].fillna("").astype(str)
    if group_names is None:
        counts = genes[genes != ""].value_counts()
        hub_names = counts[counts >= min_cpgs].sort_index().index.tolist()
        group_names = hub_names + ["other"]
    else:
        group_names = list(group_names)
        if "other" not in group_names:
            group_names.append("other")

    gene_to_id = {name: idx for idx, name in enumerate(group_names) if name != "other"}
    other_id = group_names.index("other")
    group_ids = torch.as_tensor([gene_to_id.get(gene, other_id) for gene in genes], dtype=torch.long)
    return group_ids, group_names


def load_annotations(artifacts_dir, cpg_sites=None, annotation_path=None):
    annotations_path = Path(artifacts_dir) / "annotations.parquet"
    if annotations_path.exists():
        return pd.read_parquet(annotations_path)
    if cpg_sites is None:
        raise FileNotFoundError(f"Missing annotations for pooling: {annotations_path}")
    return load_panel_annotations(cpg_sites, annotation_path=annotation_path)
