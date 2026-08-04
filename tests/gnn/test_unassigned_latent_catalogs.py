import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.gnn.build_unassigned_latent_catalogs import (
    build_unassigned_latent_catalogs,
    canonicalize_partition_labels,
)
from src.gnn.catalogs import load_expert_catalog


def test_canonicalize_partition_labels():
    unassigned_indices = np.array([100, 50, 200, 10, 300, 5])
    # raw labels: unassigned indices [100, 50, 200] -> cluster 0 (min index 50)
    #             unassigned indices [10, 300, 5] -> cluster 1 (min index 5)
    raw_labels = np.array([0, 0, 0, 1, 1, 1])

    canonical_labels = canonicalize_partition_labels(raw_labels, unassigned_indices)

    # Since cluster 1 has min index 5, it should become 0
    # Cluster 0 has min index 50, so it should become 1
    expected = np.array([1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(canonical_labels, expected)


def test_latent_catalogs_build_if_artifacts_exist():
    artifacts_dir = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833")
    source_cat_dir = artifacts_dir / "catalogs" / "go" / "go_bp_panel3833_v1"
    if not source_cat_dir.exists():
        pytest.skip("Source GO catalog go_bp_panel3833_v1 not found")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Test genomic position method fast
        results = build_unassigned_latent_catalogs(
            artifacts_dir=artifacts_dir,
            source_catalog_dir=source_cat_dir,
            k_clusters=16,
            methods=["genomic_position"],
        )

        assert "genomic_position" in results
        cat_dir = results["genomic_position"]
        assert cat_dir.exists()

        catalog = load_expert_catalog(cat_dir)
        assert catalog.num_experts == 16
        assert catalog.num_cpgs == 3833
        assert catalog.num_unassigned == 1339  # 3833 - 2494
