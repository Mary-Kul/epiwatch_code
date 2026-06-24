import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


COLUMN_ALIASES = {
    "cpg": ["Name", "IlmnID", "ID", "ID_REF", "Probe_ID", "probe_id", "CpG"],
    "chrom": ["CHR", "chr", "chrom", "Chromosome", "chromosome"],
    "pos": ["MAPINFO", "pos", "Position", "coordinate", "Coordinate", "mapinfo"],
    "strand": ["Strand", "strand", "Forward_Sequence_Strand"],
    "gene": ["UCSC_RefGene_Name", "GencodeBasicV12_NAME", "gene", "Gene"],
    "gene_group": ["UCSC_RefGene_Group", "GencodeBasicV12_Group", "gene_group"],
    "island_relation": ["Relation_to_UCSC_CpG_Island", "Relation_to_Island", "island_relation"],
    "island_name": ["UCSC_CpG_Islands_Name", "Islands_Name", "CpG_Island_Name", "island_name"],
    "source_seq": ["SourceSeq", "source_seq", "Sequence", "seq"],
    "distance_to_tss": ["Distance_to_TSS", "dist_to_tss", "distance_to_tss"],
}


def _find_column(columns, aliases):
    for alias in aliases:
        if alias in columns:
            return alias
    lower_map = {col.lower(): col for col in columns}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def read_annotation_table(path):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    if sep == ",":
        manifest_bounds = _find_illumina_assay_bounds(path)
        if manifest_bounds is not None:
            skiprows, nrows = manifest_bounds
            return pd.read_csv(path, sep=sep, skiprows=skiprows, nrows=nrows, low_memory=False)
    return pd.read_csv(path, sep=sep, comment="#", low_memory=False)


def _find_illumina_assay_bounds(path):
    assay_idx = None
    control_idx = None
    with open(path) as handle:
        for idx, line in enumerate(handle):
            section = line.split(",", 1)[0].strip()
            if section == "[Assay]":
                assay_idx = idx
            elif assay_idx is not None and section == "[Controls]":
                control_idx = idx
                break

    if assay_idx is None:
        return None

    skiprows = assay_idx + 1
    if control_idx is None:
        return skiprows, None

    header_idx = assay_idx + 1
    nrows = max(control_idx - header_idx - 1, 0)
    return skiprows, nrows


def normalize_chrom(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower().startswith("chr"):
        text = text[3:]
    if text in {"23", "X"}:
        return "X"
    if text in {"24", "Y"}:
        return "Y"
    if text in {"25", "M", "MT"}:
        return "M"
    return text


def chrom_to_numeric(chrom):
    if chrom is None or pd.isna(chrom):
        return np.nan
    if chrom == "X":
        return 23.0
    if chrom == "Y":
        return 24.0
    if chrom == "M":
        return 25.0
    try:
        return float(chrom)
    except ValueError:
        return np.nan


def parse_first_gene(value):
    if pd.isna(value):
        return ""
    return str(value).split(";")[0].strip()


def parse_island_interval(value):
    if pd.isna(value):
        return (np.nan, np.nan)
    text = str(value)
    match = re.search(r":(\d+)-(\d+)", text)
    if not match:
        return (np.nan, np.nan)
    start = float(match.group(1))
    end = float(match.group(2))
    return (start, end)


def load_panel_annotations(cpg_sites, annotation_path=None, allow_missing=False):
    cpg_sites = list(cpg_sites)
    base = pd.DataFrame({"cpg": cpg_sites})

    if annotation_path is None:
        if not allow_missing:
            raise ValueError(
                "annotation_path is required for genomic node features. "
                "Pass an Illumina hg19 manifest/annotation table or use "
                "--allow-missing-reference for smoke tests only."
            )
        logger.warning("No annotation table provided; writing placeholder annotations.")
        return _placeholder_annotations(base)

    raw = read_annotation_table(annotation_path)
    rename = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        column = _find_column(raw.columns, aliases)
        if column is not None:
            rename[column] = canonical

    if "cpg" not in rename.values():
        raise ValueError(f"Could not find CpG ID column in {annotation_path}")

    ann = raw.rename(columns=rename)
    keep_columns = [col for col in COLUMN_ALIASES if col in ann.columns]
    ann = ann[keep_columns].drop_duplicates("cpg")
    merged = base.merge(ann, on="cpg", how="left")

    if "chrom" in merged:
        merged["chrom"] = merged["chrom"].map(normalize_chrom)
    else:
        merged["chrom"] = None

    if "pos" in merged:
        merged["pos"] = pd.to_numeric(merged["pos"], errors="coerce")
    else:
        merged["pos"] = np.nan

    for col in ["strand", "gene", "gene_group", "island_relation", "island_name", "source_seq"]:
        if col not in merged:
            merged[col] = ""
        merged[col] = merged[col].fillna("").astype(str)

    if "distance_to_tss" not in merged:
        merged["distance_to_tss"] = np.nan
    merged["distance_to_tss"] = pd.to_numeric(merged["distance_to_tss"], errors="coerce")
    merged["gene_first"] = merged["gene"].map(parse_first_gene)
    merged["annotation_found"] = merged["chrom"].notna() & merged["pos"].notna()

    starts, ends = zip(*merged["island_name"].map(parse_island_interval))
    merged["island_start"] = starts
    merged["island_end"] = ends
    merged["island_length"] = merged["island_end"] - merged["island_start"]
    merged["genome_build"] = "hg19"
    return merged


def _placeholder_annotations(base):
    ann = base.copy()
    ann["chrom"] = None
    ann["pos"] = np.nan
    ann["strand"] = ""
    ann["gene"] = ""
    ann["gene_group"] = ""
    ann["island_relation"] = ""
    ann["island_name"] = ""
    ann["source_seq"] = ""
    ann["distance_to_tss"] = np.nan
    ann["gene_first"] = ""
    ann["annotation_found"] = False
    ann["island_start"] = np.nan
    ann["island_end"] = np.nan
    ann["island_length"] = np.nan
    ann["genome_build"] = "unknown"
    return ann


def build_positional_features(annotations):
    ann = annotations.copy()
    chrom_numeric = ann["chrom"].map(chrom_to_numeric).astype(float)
    chrom_feature = np.nan_to_num(chrom_numeric / 25.0, nan=0.0)

    pos_norm = np.zeros(len(ann), dtype=np.float32)
    for chrom, idx in ann.groupby("chrom", dropna=True).groups.items():
        values = ann.loc[idx, "pos"].astype(float)
        min_pos = values.min()
        max_pos = values.max()
        denom = max(max_pos - min_pos, 1.0)
        pos_norm[list(idx)] = ((values - min_pos) / denom).astype(np.float32)

    relation = ann["island_relation"].str.lower()
    island_flag = relation.str.contains("island", na=False).astype(np.float32).to_numpy()
    shore_flag = relation.str.contains("shore", na=False).astype(np.float32).to_numpy()
    shelf_flag = relation.str.contains("shelf", na=False).astype(np.float32).to_numpy()

    island_length = ann["island_length"].astype(float).replace([np.inf, -np.inf], np.nan)
    island_length_norm = _minmax_fill(island_length, fill=0.0)
    island_start_norm = _minmax_fill(ann["island_start"].astype(float), fill=0.0)
    island_end_norm = _minmax_fill(ann["island_end"].astype(float), fill=0.0)

    distance = ann["distance_to_tss"].abs().astype(float)
    distance_norm = _minmax_fill(distance, fill=1.0)

    gene_present = (ann["gene_first"].str.len() > 0).astype(np.float32).to_numpy()
    minus_strand = ann["strand"].str.contains("-", regex=False).astype(np.float32).to_numpy()

    features = np.column_stack(
        [
            chrom_feature,
            pos_norm,
            island_flag,
            shore_flag,
            shelf_flag,
            island_start_norm,
            island_end_norm,
            island_length_norm,
            distance_norm,
            gene_present * (1.0 - minus_strand),
        ]
    ).astype(np.float32)
    names = [
        "chrom_norm",
        "pos_norm_by_chrom",
        "island_flag",
        "shore_flag",
        "shelf_flag",
        "island_start_norm",
        "island_end_norm",
        "island_length_norm",
        "distance_to_tss_norm",
        "gene_present_plus_strand",
    ]
    return features, names


def _minmax_fill(series, fill):
    valid = series.dropna()
    if valid.empty:
        return np.full(len(series), fill, dtype=np.float32)
    min_value = valid.min()
    max_value = valid.max()
    denom = max(max_value - min_value, 1.0)
    out = ((series - min_value) / denom).fillna(fill)
    return out.astype(np.float32).to_numpy()

