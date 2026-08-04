import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class InterpretabilityConfig:
    experiment_dir: Path = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/experiments/_frozen_current_best_exp11b")
    data_root: Path = Path("/workspace/data/computage_bench")
    panel_path: Path = Path("/workspace/data/CpG_sites_names.tsv")
    split_json: Path = Path("/workspace/data/computage_bench/computage_train_stratified_split.json")
    benchmark_split_json: Path = Path("/workspace/data/computage_bench/gnn_benchmark_split.json")
    output_dir: Optional[Path] = None

    # IG parameters
    n_steps: int = 32
    method: str = "gauss-legendre"  # "gauss-legendre" or "riemann"
    batch_size: int = 4
    device: str = "cuda"
    max_samples: Optional[int] = None

    # Analysis parameters
    fdr_alpha: float = 0.05
    cov_type: str = "HC1"

    def __post_init__(self):
        self.experiment_dir = Path(self.experiment_dir)
        self.data_root = Path(self.data_root)
        self.panel_path = Path(self.panel_path)
        self.split_json = Path(self.split_json)
        self.benchmark_split_json = Path(self.benchmark_split_json)
        if self.output_dir is None:
            self.output_dir = self.experiment_dir / "interpretability"
        else:
            self.output_dir = Path(self.output_dir)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "InterpretabilityConfig":
        return cls(
            experiment_dir=Path(getattr(args, "experiment_dir", "/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/experiments/_frozen_current_best_exp11b")),
            data_root=Path(getattr(args, "data_root", "/workspace/data/computage_bench")),
            panel_path=Path(getattr(args, "panel_path", "/workspace/data/CpG_sites_names.tsv")),
            split_json=Path(getattr(args, "split_json", "/workspace/data/computage_bench/computage_train_stratified_split.json")),
            benchmark_split_json=Path(getattr(args, "benchmark_split_json", "/workspace/data/computage_bench/gnn_benchmark_split.json")),
            output_dir=Path(args.output_dir) if getattr(args, "output_dir", None) else None,
            n_steps=getattr(args, "n_steps", 32),
            method=getattr(args, "method", "gauss-legendre"),
            batch_size=getattr(args, "batch_size", 16),
            device=getattr(args, "device", "cuda"),
            max_samples=getattr(args, "max_samples", None),
            fdr_alpha=getattr(args, "fdr_alpha", 0.05),
            cov_type=getattr(args, "cov_type", "HC1"),
        )
