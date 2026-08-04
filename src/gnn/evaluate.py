import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loading import load_split_info
from src.feature_sets import get_panel_3833
from src.gnn.catalogs import load_expert_catalog
from src.gnn.checkpointing import load_checkpoint_v2
from src.gnn.dataset import MethylationGraphDataset, require_torch
from src.gnn.groups import load_chromosome_groups, load_gene_hub_groups, load_annotations
from src.gnn.model import SequenceGraphAgeModel, degree_histogram

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def checkpoint_filename(readout_mode):
    return "gnn_age.pt" if readout_mode == "flat" else f"gnn_age_{readout_mode}.pt"


def mode_filename(base_name, readout_mode):
    if readout_mode == "flat":
        return base_name
    stem, suffix = base_name.rsplit(".", 1)
    return f"{stem}_{readout_mode}.{suffix}"


def resolve_checkpoint_path(args, active_readout_mode):
    if args.checkpoint_path:
        return Path(args.checkpoint_path)

    if args.experiment_dir:
        models_dir = Path(args.experiment_dir) / "models"
        preferred = models_dir / checkpoint_filename(active_readout_mode)
        if preferred.exists():
            return preferred
        matches = sorted(models_dir.glob("gnn_age*.pt"))
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(f"No checkpoints found in {models_dir}")
        return matches[0]

    return Path(args.artifacts_dir) / "models" / checkpoint_filename(active_readout_mode)


def evaluate(args):
    # Guard test / benchmark evaluations unless allow_final_evaluation is explicitly passed!
    if args.evaluation_split in {"test", "benchmark"} and not args.allow_final_evaluation:
        raise ValueError(
            f"Evaluation on split '{args.evaluation_split}' is guarded to prevent data leakage. "
            f"Pass --allow-final-evaluation to proceed."
        )

    torch, _ = require_torch()
    from torch_geometric.loader import DataLoader

    artifacts_dir = Path(args.artifacts_dir)
    output_dir = Path(args.experiment_dir) if args.experiment_dir else artifacts_dir
    metrics_dir = output_dir / ("benchmark_eval/metrics" if args.evaluation_split == "benchmark" else "metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)

    cpg_sites = get_panel_3833(args.panel_path)
    splits, sample_metadata = load_split_info(args.split_json)

    split_key = args.evaluation_split
    if split_key == "benchmark" and "benchmark" not in splits and "test" in splits:
        # gnn_benchmark_split.json stores the benchmark cohort under "test"
        split_key = "test"
    if split_key not in splits:
        raise KeyError(f"Requested evaluation_split '{args.evaluation_split}' not found in split JSON. Available: {list(splits.keys())}")

    eval_sample_ids = splits[split_key]
    logger.info("Evaluating on split '%s' (%d samples)", split_key, len(eval_sample_ids))

    graph_artifacts_dir = args.graph_artifacts_dir
    if not graph_artifacts_dir and args.experiment_dir:
        if (Path(args.experiment_dir) / "edge_index.pt").exists():
            graph_artifacts_dir = args.experiment_dir
            logger.info("Auto-detected graph artifacts in %s", graph_artifacts_dir)

    eval_ds = MethylationGraphDataset(
        eval_sample_ids,
        sample_metadata,
        cpg_sites,
        args.data_root,
        artifacts_dir,
        graph_artifacts_dir=graph_artifacts_dir,
        max_samples=args.max_test_samples,
    )
    loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False)

    requested_mode = args.readout_mode or args.pooling_mode
    checkpoint_path = resolve_checkpoint_path(args, requested_mode)
    checkpoint = load_checkpoint_v2(checkpoint_path, map_location="cpu")

    readout_mode = checkpoint.get("readout_mode", checkpoint.get("pooling_mode", requested_mode))

    config_params = {}
    if args.config:
        try:
            with open(args.config) as f:
                config_params = json.load(f)
        except Exception as e:
            logger.warning("Could not load config file for fallbacks: %s", e)

    num_nodes = checkpoint.get("num_nodes", len(cpg_sites))
    positional_dim = checkpoint.get("positional_dim", eval_ds.positional_features.shape[1])
    sequence_dim = checkpoint.get("sequence_dim", eval_ds.sequence_features.shape[1])
    hidden_dim = checkpoint.get("hidden_dim", config_params.get("hidden_dim", 32))
    conv_type = checkpoint.get("conv_type", config_params.get("conv_type", "pna"))
    dropout = checkpoint.get("dropout", config_params.get("dropout", 0.2))
    group_head_dim = checkpoint.get("group_head_dim", config_params.get("group_head_dim", 1))
    group_combiner = checkpoint.get("group_combiner", config_params.get("group_combiner"))
    if group_combiner == "none":
        group_combiner = None

    group_ids = None
    group_names = checkpoint.get("group_names")
    membership_matrix = None
    expert_catalog = None

    if readout_mode in {"go_linear_skip", "flat_plus_go_correction"}:
        catalog_version = checkpoint.get("catalog_version", "go_bp_panel3833_v1")
        catalog_dir = args.catalog_dir or (artifacts_dir / "catalogs" / "go" / catalog_version)
        expert_catalog = load_expert_catalog(catalog_dir, cpg_sites=cpg_sites)
        group_names = expert_catalog.expert_names
        # Keep catalog on CPU until device is chosen; moved below with model.
    elif readout_mode == "chromosome":
        group_ids, loaded_group_names = load_chromosome_groups(
            artifacts_dir,
            len(cpg_sites),
            cpg_sites=cpg_sites,
            annotation_path=args.annotation_path,
        )
        group_names = group_names or loaded_group_names
    elif readout_mode == "gene_hub":
        group_ids, group_names = load_gene_hub_groups(
            artifacts_dir,
            len(cpg_sites),
            cpg_sites=cpg_sites,
            annotation_path=args.annotation_path,
            min_cpgs=checkpoint.get("gene_hub_min_cpgs", args.gene_hub_min_cpgs),
            group_names=group_names,
        )
    elif readout_mode == "go_expert":
        from src.gnn.groups import load_go_expert_groups

        membership_matrix, loaded_group_names = load_go_expert_groups(artifacts_dir)
        group_names = group_names or loaded_group_names

    edge_index = eval_ds.edge_index
    degree = degree_histogram(edge_index, len(cpg_sites)) if conv_type == "pna" else None
    model = SequenceGraphAgeModel(
        num_nodes=num_nodes,
        positional_dim=positional_dim,
        sequence_dim=sequence_dim,
        hidden_dim=hidden_dim,
        conv_type=conv_type,
        degree=degree,
        dropout=dropout,
        edge_index=edge_index,
        edge_attr=eval_ds.edge_attr if conv_type == "pna" else None,
        positional_features=eval_ds.positional_features,
        sequence_features=eval_ds.sequence_features,
        pooling_mode=checkpoint.get("pooling_mode", readout_mode),
        readout_mode=readout_mode,
        group_ids=group_ids,
        group_names=group_names,
        group_head_dim=group_head_dim,
        group_combiner=group_combiner,
        membership_matrix=membership_matrix,
        expert_catalog=expert_catalog,
    )

    state_dict = {
        key: value
        for key, value in checkpoint["model_state_dict"].items()
        if not key.startswith("static_")
    }

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        if "size mismatch for chromosome_heads" in str(e) and readout_mode == "chromosome":
            logger.info("Size mismatch detected with numerical sorting. Retrying with lexicographical chromosome sorting...")
            annotations = load_annotations(artifacts_dir, cpg_sites=cpg_sites, annotation_path=args.annotation_path)
            chrom = annotations["chrom"].fillna("").astype(str)
            lex_chrom_names = sorted([name for name in chrom.unique() if name], key=lambda x: str(x))
            chrom_to_id = {name: idx for idx, name in enumerate(lex_chrom_names)}
            group_ids = torch.as_tensor([chrom_to_id.get(name, -1) for name in chrom], dtype=torch.long)

            model = SequenceGraphAgeModel(
                num_nodes=num_nodes,
                positional_dim=positional_dim,
                sequence_dim=sequence_dim,
                hidden_dim=hidden_dim,
                conv_type=conv_type,
                degree=degree,
                dropout=dropout,
                edge_index=edge_index,
                edge_attr=eval_ds.edge_attr if conv_type == "pna" else None,
                positional_features=eval_ds.positional_features,
                sequence_features=eval_ds.sequence_features,
                pooling_mode=checkpoint.get("pooling_mode", readout_mode),
                readout_mode=readout_mode,
                group_ids=group_ids,
                group_names=lex_chrom_names,
                group_head_dim=group_head_dim,
                group_combiner=group_combiner,
            )
            model.load_state_dict(state_dict)
            logger.info("Successfully loaded state dict with lexicographical chromosome sorting!")
        else:
            raise e

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if expert_catalog is not None:
        expert_catalog = expert_catalog.to(device)
        model.expert_catalog = expert_catalog
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            y_true.extend(batch.y.view(-1).detach().cpu().numpy().tolist())
            y_pred.extend(pred.detach().cpu().numpy().tolist())

    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    mse = mean_squared_error(y_true, y_pred)
    pearson_corr, _ = pearsonr(y_true, y_pred) if len(y_true) > 1 else (0.0, 0.0)
    metrics = {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(pearson_corr),
        "num_test_samples": int(len(y_true)),
        "evaluation_split": args.evaluation_split,
    }
    metrics_name = mode_filename("gnn_age.json", readout_mode)
    predictions_name = mode_filename("gnn_age_predictions.npy", readout_mode)
    with open(metrics_dir / metrics_name, "w") as handle:
        json.dump(metrics, handle, indent=2)
    np.save(metrics_dir / predictions_name, np.column_stack([y_true, y_pred]))
    logger.info("Evaluation metrics: %s", metrics)


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None, help="Path to a JSON train config.")
    config_args, remaining = config_parser.parse_known_args()

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to a JSON train config.")
    parser.add_argument("--feature-set", default="panel3833", choices=["panel3833"])
    parser.add_argument("--artifacts-dir", default="/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833")
    parser.add_argument("--data-root", default="/workspace/data/computage_bench")
    parser.add_argument("--panel-path", default="/workspace/data/CpG_sites_names.tsv")
    parser.add_argument("--split-json", default="/workspace/data/computage_bench/gnn_e1e4_train_val_test_split.json")
    parser.add_argument("--annotation-path", default="/workspace/data/humanmethylation450_15017482_v1-2.csv")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--pooling-mode", choices=["flat", "chromosome", "gene_hub", "go_expert"], default="flat")
    parser.add_argument(
        "--readout-mode",
        choices=["flat", "chromosome", "gene_hub", "go_expert", "go_linear_skip", "flat_plus_go_correction"],
        default=None,
    )
    parser.add_argument("--catalog-dir", default=None, help="Path to versioned ExpertCatalog directory.")
    parser.add_argument("--evaluation-split", choices=["val", "test", "benchmark"], default="val")
    parser.add_argument(
        "--allow-final-evaluation",
        action="store_true",
        help="Explicit flag required to allow evaluation on test or benchmark split.",
    )
    parser.add_argument("--group-head-dim", type=int, default=1)
    parser.add_argument(
        "--group-combiner",
        choices=["none", "additive", "attention", "transformer", "token_attention", "token_transformer"],
        default="none",
    )
    parser.add_argument("--gene-hub-min-cpgs", type=int, default=2)
    parser.add_argument("--experiment-dir", default=None, help="Experiment directory containing models/ and metrics/.")
    parser.add_argument("--graph-artifacts-dir", default=None, help="Directory containing per-experiment graph artifacts.")
    parser.add_argument("--checkpoint-path", default=None, help="Explicit checkpoint path to evaluate.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)

    if config_args.config:
        with open(config_args.config) as f:
            config = json.load(f)
        valid_keys = {action.dest for action in parser._actions}
        config = {k: v for k, v in config.items() if k in valid_keys}
        parser.set_defaults(**config)

    parser.set_defaults(config=config_args.config)
    return parser.parse_args(remaining)


if __name__ == "__main__":
    evaluate(parse_args())
