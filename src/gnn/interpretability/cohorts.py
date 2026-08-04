import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

from src.data_loading import build_xy, load_split_info

logger = logging.getLogger(__name__)


class CohortManager:
    """
    Manages loading of sample IDs, metadata, and methylation data for interpretability cohorts.
    """

    def __init__(
        self,
        data_root: Path = Path("/workspace/data/computage_bench"),
        split_json: Path = Path("/workspace/data/computage_bench/computage_train_stratified_split.json"),
        benchmark_split_json: Path = Path("/workspace/data/computage_bench/gnn_benchmark_split.json"),
        panel_path: Path = Path("/workspace/data/CpG_sites_names.tsv"),
        artifacts_dir: Path = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833"),
    ):
        self.data_root = Path(data_root)
        self.split_json = Path(split_json)
        self.benchmark_split_json = Path(benchmark_split_json)
        self.panel_path = Path(panel_path)
        self.artifacts_dir = Path(artifacts_dir)

        self._load_metadata()

    def _load_metadata(self):
        if self.split_json.exists():
            self.train_splits, self.train_metadata = load_split_info(self.split_json)
        else:
            self.train_splits, self.train_metadata = {}, {}

        if self.benchmark_split_json.exists():
            self.benchmark_splits, self.benchmark_metadata = load_split_info(self.benchmark_split_json)
        else:
            self.benchmark_splits, self.benchmark_metadata = {}, {}

        self.all_sample_metadata: Dict[str, Any] = {}
        self.all_sample_metadata.update(self.train_metadata)
        self.all_sample_metadata.update(self.benchmark_metadata)

    def get_cohort_sample_ids(self, cohort_name: str, max_samples: Optional[int] = None) -> List[str]:
        """
        Supported cohort_names (handles both hyphen and underscore):
        - 'hc-train' / 'hc_train': Training set from train split JSON
        - 'hc-val' / 'hc_val': Validation set from train split JSON
        - 'hc-test' / 'hc_test': Test set from train split JSON
        - 'benchmark' / 'benchmark-all' / 'benchmark_all': All benchmark samples
        - 'benchmark-hc' / 'benchmark_hc': Healthy controls in benchmark
        - 'benchmark-disease' / 'benchmark_disease': Non-HC samples in benchmark
        """
        norm_name = cohort_name.replace("-", "_")

        if norm_name in {"hc_train", "train"}:
            sample_ids = self.train_splits.get("train", [])
        elif norm_name in {"hc_val", "val"}:
            sample_ids = self.train_splits.get("val", [])
        elif norm_name in {"hc_test", "test"}:
            sample_ids = self.train_splits.get("test", [])
        elif norm_name in {"benchmark", "benchmark_all"}:
            sample_ids = self.benchmark_splits.get(
                "test", self.benchmark_splits.get("benchmark", list(self.benchmark_metadata.keys()))
            )
        elif norm_name == "benchmark_hc":
            all_bench = self.get_cohort_sample_ids("benchmark")
            sample_ids = [sid for sid in all_bench if self.all_sample_metadata.get(sid, {}).get("Class") == "HC"]
        elif norm_name == "benchmark_disease":
            all_bench = self.get_cohort_sample_ids("benchmark")
            sample_ids = [sid for sid in all_bench if self.all_sample_metadata.get(sid, {}).get("Class") != "HC"]
        else:
            # Custom cohort (e.g. disease condition name like 'HIV', 'PD', 'RA')
            all_bench = self.get_cohort_sample_ids("benchmark")
            sample_ids = [
                sid
                for sid in all_bench
                if self.all_sample_metadata.get(sid, {}).get("Condition") == cohort_name
                or self.all_sample_metadata.get(sid, {}).get("Class") == cohort_name
            ]
            if not sample_ids:
                raise ValueError(f"Cohort '{cohort_name}' returned 0 samples.")

        if max_samples:
            # For benchmark cohorts, stratify by Class so disease-specific
            # analyses are not dominated by the first contiguous block (e.g. CVD).
            if norm_name in {"benchmark", "benchmark_all", "benchmark_disease"}:
                sample_ids = self._stratify_sample_ids(sample_ids, max_samples, key="Class")
            else:
                sample_ids = sample_ids[:max_samples]

        return sample_ids

    def _stratify_sample_ids(
        self, sample_ids: List[str], max_samples: int, key: str = "Class"
    ) -> List[str]:
        """
        Take up to floor(max_samples / n_groups) from each group.
        Do not top-up from leftovers — that would unbalance large classes
        (e.g. CVD) when small classes (PGS/RSD) cannot fill their quota.
        """
        from collections import defaultdict

        by_key: Dict[str, List[str]] = defaultdict(list)
        for sid in sample_ids:
            group = str(self.all_sample_metadata.get(sid, {}).get(key, "unknown"))
            by_key[group].append(sid)

        groups = sorted(by_key.keys())
        if not groups:
            return sample_ids[:max_samples]

        quota = max(1, max_samples // len(groups))
        selected: List[str] = []
        for group in groups:
            selected.extend(by_key[group][:quota])
        return selected


    def load_cohort_data(
        self,
        cohort_name: str,
        cpg_sites: List[str],
        max_samples: Optional[int] = None,
        impute_values: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[str]]:
        """
        Returns:
            X: np.ndarray [S, N] float32 (imputed methylation matrix)
            y_age: np.ndarray [S] float32
            meta_df: pd.DataFrame [S, cols] with metadata
            sample_ids: List[str]
        """
        sample_ids = self.get_cohort_sample_ids(cohort_name, max_samples=max_samples)

        X, y_age, y_class, sample_ids = build_xy(
            sample_ids,
            self.all_sample_metadata,
            cpg_sites,
            self.data_root,
        )

        if impute_values is None:
            impute_path = self.artifacts_dir / "methylation_impute.npy"
            if not impute_path.exists():
                impute_path = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/methylation_impute.npy")
            if impute_path.exists():
                impute_values = np.load(impute_path)

        if impute_values is not None:
            X = np.where(np.isnan(X), impute_values[None, :], X).astype(np.float32)

        meta_records = []
        for sid in sample_ids:
            meta = self.all_sample_metadata.get(sid, {})
            meta_records.append({
                "SampleID": sid,
                "DatasetID": meta.get("DatasetID", "unknown"),
                "Age": meta.get("Age", np.nan),
                "Class": meta.get("Class", "unknown"),
                "Condition": meta.get("Condition", "unknown"),
                "Gender": meta.get("Gender", "unknown"),
                "Tissue": meta.get("Tissue", "unknown"),
                "SourceSplit": meta.get("SourceSplit", "unknown"),
            })
        meta_df = pd.DataFrame(meta_records)

        return X, y_age, meta_df, sample_ids
