import logging

import numpy as np
import pandas as pd

from src.gnn.config import SequenceConfig

logger = logging.getLogger(__name__)


FEATURE_NAMES = [
    "gc_content",
    "cpg_density",
    "upstream_gc_content",
    "downstream_gc_content",
    "local_a_frequency",
    "local_t_frequency",
    "local_c_frequency",
    "local_g_frequency",
]


def build_sequence_features(annotations, fasta_path=None, config=None, allow_missing=False):
    config = config or SequenceConfig()
    fasta = _open_fasta(fasta_path) if fasta_path else None
    rows = []
    sequences = []

    for row in annotations.itertuples(index=False):
        seq = _sequence_from_annotation(row, fasta, config)
        if seq is None:
            if not allow_missing:
                raise ValueError(
                    f"Missing sequence for {row.cpg}. Provide SourceSeq in annotation "
                    "or pass an hg19 FASTA with --fasta-path."
                )
            seq = "N" * config.context_bp
        seq = _normalise_context(seq, config.context_bp)
        sequences.append(seq)
        rows.append(compute_statistical_features(seq, config))

    features = np.vstack(rows).astype(np.float32)
    seq_df = pd.DataFrame({"cpg": annotations["cpg"].to_numpy(), "sequence": sequences})
    feature_df = pd.DataFrame(features, columns=FEATURE_NAMES)
    feature_df.insert(0, "cpg", annotations["cpg"].to_numpy())
    return features, feature_df, seq_df


def compute_statistical_features(sequence, config=None):
    config = config or SequenceConfig()
    seq = sequence.upper()
    upstream = seq[: config.upstream_bp]
    downstream = seq[config.upstream_bp + 2 : config.upstream_bp + 2 + config.downstream_bp]

    local_start = max(config.upstream_bp - 4, 0)
    local_end = min(local_start + config.local_bp, len(seq))
    local = seq[local_start:local_end]

    return np.array(
        [
            _gc_fraction(seq),
            _cpg_density(seq),
            _gc_fraction(upstream),
            _gc_fraction(downstream),
            _base_fraction(local, "A"),
            _base_fraction(local, "T"),
            _base_fraction(local, "C"),
            _base_fraction(local, "G"),
        ],
        dtype=np.float32,
    )


def _open_fasta(fasta_path):
    try:
        from pyfaidx import Fasta
    except ImportError as exc:
        raise ImportError("pyfaidx is required to read FASTA files. Install requirements.txt.") from exc
    return Fasta(str(fasta_path), as_raw=True, sequence_always_upper=True)


def _sequence_from_annotation(row, fasta, config):
    source_seq = getattr(row, "source_seq", "")
    if isinstance(source_seq, str) and len(source_seq.strip()) >= config.context_bp:
        return source_seq.strip()

    if fasta is None:
        return None

    chrom = getattr(row, "chrom", None)
    pos = getattr(row, "pos", np.nan)
    if chrom is None or pd.isna(pos):
        return None

    chrom_name = f"chr{chrom}" if f"chr{chrom}" in fasta.keys() else str(chrom)
    if chrom_name not in fasta.keys():
        return None

    # Illumina MAPINFO is 1-based and points to the C in the CpG dinucleotide.
    start0 = int(pos) - 1 - config.upstream_bp
    end0 = int(pos) - 1 + 2 + config.downstream_bp
    if start0 < 0:
        return None
    return fasta[chrom_name][start0:end0]


def _normalise_context(sequence, expected_len):
    seq = "".join(base if base in "ATCGNatcgn" else "N" for base in sequence).upper()
    if len(seq) >= expected_len:
        return seq[:expected_len]
    return seq + ("N" * (expected_len - len(seq)))


def _base_fraction(sequence, base):
    if not sequence:
        return 0.0
    seq = sequence.upper()
    known = sum(1 for char in seq if char in "ATCG")
    unknown = len(seq) - known
    return (seq.count(base) + 0.25 * unknown) / len(seq)


def _gc_fraction(sequence):
    return _base_fraction(sequence, "G") + _base_fraction(sequence, "C")


def _cpg_density(sequence):
    seq = sequence.upper()
    if len(seq) < 2:
        return 0.0
    valid_pairs = len(seq) - 1
    return sum(1 for idx in range(valid_pairs) if seq[idx : idx + 2] == "CG") / valid_pairs

