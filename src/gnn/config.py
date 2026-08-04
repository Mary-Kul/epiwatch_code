from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GNNPaths:
    data_root: Path = Path("/workspace/data/computage_bench")
    panel_path: Path = Path("/workspace/data/CpG_sites_names.tsv")
    split_json: Path = Path("/workspace/data/computage_bench/balanced_train_test_split.json")
    artifacts_root: Path = Path("/workspace/epiwatch_code/artifacts/gnn")

    def feature_dir(self, feature_set: str) -> Path:
        return self.artifacts_root / feature_set


@dataclass(frozen=True)
class SequenceConfig:
    context_bp: int = 122
    upstream_bp: int = 60
    downstream_bp: int = 60
    local_bp: int = 10


@dataclass(frozen=True)
class GraphConfig:
    corr_threshold: float = 0.70
    same_chrom_corr_threshold: float = 0.68
    local_corr_threshold: float = 0.66
    local_distance_bp: int = 100_000
    edge_mode: str = "all"  # all | functional_only | functional_chromosome | functional_proximity | functional_gene | gene_chromosome
    same_gene_corr_threshold: float = 0.66


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    epochs: int = 140
    batch_size: int = 1
    learning_rate: float = 5e-4
    weight_decay: float = 5e-3
    val_fraction: float = 0.1

