import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.gnn.build_multilevel_go_catalog import (
    build_multilevel_go_catalog,
    compute_dag_distances,
    filter_jaccard_redundancy,
)
from src.gnn.catalogs import load_expert_catalog


def test_jaccard_redundancy_filter():
    candidates = [
        {"go_id": "GO:1", "name": "t1", "n_cpgs": 30, "cpg_indices": list(range(30))},
        {"go_id": "GO:2", "name": "t2", "n_cpgs": 30, "cpg_indices": list(range(30))},  # Jaccard 1.0 with t1
        {"go_id": "GO:3", "name": "t3", "n_cpgs": 40, "cpg_indices": list(range(10, 50))},
    ]

    kept, dropped = filter_jaccard_redundancy(candidates, jaccard_threshold=0.8)
    assert len(kept) == 2
    assert len(dropped) == 1
    assert dropped[0]["go_id"] == "GO:2"


def test_full_multilevel_go_catalog_build_if_artifacts_exist():
    artifacts_dir = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833")
    if not (artifacts_dir / "go_experts" / "go_experts.json").exists():
        pytest.skip("go_experts.json not found")

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "catalog_test"
        catalog_dir = build_multilevel_go_catalog(
            artifacts_dir=artifacts_dir,
            catalog_version="test_multilevel_v1",
            output_dir=out_dir,
            min_specific_cpgs=30,
            max_specific_cpgs=120,
        )

        assert catalog_dir.exists()
        assert (catalog_dir / "manifest.json").exists()
        assert (catalog_dir / "terms.json").exists()
        assert (catalog_dir / "parent_edges.json").exists()
        assert (catalog_dir / "audit.json").exists()

        catalog = load_expert_catalog(catalog_dir)
        assert catalog.catalog_type == "go_biological_process_multilevel"
        assert catalog.num_experts > 0
        assert catalog.membership.shape[1] == 3833

        with open(catalog_dir / "terms.json") as f:
            terms = json.load(f)
            assert len(terms) == catalog.num_experts

        with open(catalog_dir / "parent_edges.json") as f:
            edges = json.load(f)
            assert isinstance(edges, list)
