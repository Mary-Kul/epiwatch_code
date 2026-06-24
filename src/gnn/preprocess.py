import argparse
import json
import logging
from pathlib import Path

import numpy as np

from src.data_loading import build_xy, load_split_info
from src.feature_sets import get_panel_3833
from src.gnn.config import GNNPaths, GraphConfig, SequenceConfig
from src.gnn.graph_building import build_comethylation_graph, save_graph_artifacts
from src.gnn.manifest import build_positional_features, load_panel_annotations
from src.gnn.sequence_features import FEATURE_NAMES, build_sequence_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def validate_data(paths):
    required = [paths.panel_path, paths.split_json, paths.data_root / "data" / "train", paths.data_root / "data" / "benchmark"]
    missing = [str(path) for path in required if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required data paths: {missing}")

    parquet_files = list((paths.data_root / "data").glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {paths.data_root / 'data'}")
    logger.info("Found %s parquet files under %s", len(parquet_files), paths.data_root / "data")
    return parquet_files


def run_preprocess(args):
    paths = GNNPaths(
        data_root=Path(args.data_root),
        panel_path=Path(args.panel_path),
        split_json=Path(args.split_json),
        artifacts_root=Path(args.artifacts_root),
    )
    output_dir = paths.feature_dir(args.feature_set)
    output_dir.mkdir(parents=True, exist_ok=True)

    validate_data(paths)
    if args.feature_set != "panel3833":
        raise ValueError("The GNN pipeline currently implements panel3833 only.")

    cpg_sites = get_panel_3833(str(paths.panel_path))
    logger.info("Loaded %s panel CpG sites", len(cpg_sites))

    annotations = load_panel_annotations(
        cpg_sites,
        annotation_path=args.annotation_path,
        allow_missing=args.allow_missing_reference,
    )
    annotations.to_parquet(output_dir / "annotations.parquet", index=False)
    coverage = {
        "num_sites": int(len(annotations)),
        "num_annotation_found": int(annotations["annotation_found"].sum()),
        "annotation_coverage": float(annotations["annotation_found"].mean()),
        "annotation_path": args.annotation_path,
        "fasta_path": args.fasta_path,
    }
    logger.info("Annotation coverage: %.2f%%", 100 * coverage["annotation_coverage"])

    positional_features, positional_names = build_positional_features(annotations)
    np.save(output_dir / "positional_features.npy", positional_features)

    sequence_features, sequence_feature_df, sequence_df = build_sequence_features(
        annotations,
        fasta_path=args.fasta_path,
        config=SequenceConfig(),
        allow_missing=args.allow_missing_reference,
    )
    np.save(output_dir / "sequence_features.npy", sequence_features)
    sequence_feature_df.to_parquet(output_dir / "sequence_features.parquet", index=False)
    sequence_df.to_parquet(output_dir / "sequences.parquet", index=False)

    splits, sample_metadata = load_split_info(str(paths.split_json))
    train_ids = splits["train"]
    if args.max_train_samples:
        train_ids = train_ids[: args.max_train_samples]
        logger.warning("Using only %s train samples for graph construction", len(train_ids))

    x_train, y_age_train, _, train_ids = build_xy(train_ids, sample_metadata, cpg_sites, str(paths.data_root))
    edge_index, edge_attr, impute_values, graph_metadata = build_comethylation_graph(
        x_train,
        annotations,
        config=GraphConfig(),
    )
    save_graph_artifacts(output_dir, edge_index, edge_attr, impute_values, graph_metadata)

    metadata = {
        "feature_set": args.feature_set,
        "num_sites": len(cpg_sites),
        "num_train_samples_for_graph": len(train_ids),
        "age_train_min": float(np.min(y_age_train)),
        "age_train_max": float(np.max(y_age_train)),
        "positional_feature_names": positional_names,
        "sequence_feature_names": FEATURE_NAMES,
        "coverage": coverage,
    }
    with open(output_dir / "preprocess_metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)

    logger.info("Preprocessing artifacts saved to %s", output_dir)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-set", default="panel3833", choices=["panel3833"])
    parser.add_argument("--data-root", default="/workspace/data/computage_bench")
    parser.add_argument("--panel-path", default="/workspace/data/CpG_sites_names.tsv")
    parser.add_argument("--split-json", default="/workspace/data/computage_bench/balanced_train_test_split.json")
    parser.add_argument("--artifacts-root", default="/workspace/epiwatch_code/artifacts/gnn")
    parser.add_argument("--annotation-path", default="/workspace/data/humanmethylation450_15017482_v1-2.csv")
    parser.add_argument("--fasta-path", default=None)
    parser.add_argument("--allow-missing-reference", action="store_true", help="Use N sequences and zero annotations for smoke tests only.")
    parser.add_argument("--max-train-samples", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run_preprocess(parse_args())

