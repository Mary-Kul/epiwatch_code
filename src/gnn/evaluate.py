import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loading import load_split_info
from src.feature_sets import get_panel_3833
from src.gnn.dataset import MethylationGraphDataset, require_torch
from src.gnn.groups import load_chromosome_groups, load_gene_hub_groups, load_annotations
from src.gnn.model import SequenceGraphAgeModel, degree_histogram

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def checkpoint_filename(pooling_mode):
    return "gnn_age.pt" if pooling_mode == "flat" else f"gnn_age_{pooling_mode}.pt"


def mode_filename(base_name, pooling_mode):
    if pooling_mode == "flat":
        return base_name
    stem, suffix = base_name.rsplit(".", 1)
    return f"{stem}_{pooling_mode}.{suffix}"


def resolve_checkpoint_path(args):
    if args.checkpoint_path:
        return Path(args.checkpoint_path)

    if args.experiment_dir:
        models_dir = Path(args.experiment_dir) / "models"
        preferred = models_dir / checkpoint_filename(args.pooling_mode)
        if preferred.exists():
            return preferred
        matches = sorted(models_dir.glob("gnn_age*.pt"))
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(f"No checkpoints found in {models_dir}")
        raise ValueError(f"Multiple checkpoints found in {models_dir}; pass --pooling-mode or --checkpoint-path.")

    return Path(args.artifacts_dir) / "models" / checkpoint_filename(args.pooling_mode)


def evaluate(args):
    torch, _ = require_torch()
    from torch_geometric.loader import DataLoader

    artifacts_dir = Path(args.artifacts_dir)
    output_dir = Path(args.experiment_dir) if args.experiment_dir else artifacts_dir
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    cpg_sites = get_panel_3833(args.panel_path)
    splits, sample_metadata = load_split_info(args.split_json)
    test_ds = MethylationGraphDataset(
        splits["test"],
        sample_metadata,
        cpg_sites,
        args.data_root,
        artifacts_dir,
        max_samples=args.max_test_samples,
    )
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    checkpoint_path = resolve_checkpoint_path(args)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    pooling_mode = checkpoint.get("pooling_mode", args.pooling_mode)

    # Use checkpoint parameters with fallback to config file if keys are missing in the checkpoint
    config_params = {}
    if args.config:
        try:
            with open(args.config) as f:
                config_params = json.load(f)
        except Exception as e:
            logger.warning("Could not load config file for fallbacks: %s", e)

    num_nodes = checkpoint.get("num_nodes", len(cpg_sites))
    positional_dim = checkpoint.get("positional_dim", test_ds.positional_features.shape[1])
    sequence_dim = checkpoint.get("sequence_dim", test_ds.sequence_features.shape[1])
    hidden_dim = checkpoint.get("hidden_dim", config_params.get("hidden_dim", 16))
    conv_type = checkpoint.get("conv_type", config_params.get("conv_type", "gcn"))
    dropout = checkpoint.get("dropout", config_params.get("dropout", 0.2))
    group_head_dim = checkpoint.get("group_head_dim", config_params.get("group_head_dim", 1))
    group_combiner = checkpoint.get("group_combiner", config_params.get("group_combiner"))
    if group_combiner == "none":
        group_combiner = None

    group_ids = None
    group_names = checkpoint.get("group_names")
    if pooling_mode == "chromosome":
        group_ids, loaded_group_names = load_chromosome_groups(
            artifacts_dir,
            len(cpg_sites),
            cpg_sites=cpg_sites,
            annotation_path=args.annotation_path,
        )
        group_names = group_names or loaded_group_names
    elif pooling_mode == "gene_hub":
        group_ids, group_names = load_gene_hub_groups(
            artifacts_dir,
            len(cpg_sites),
            cpg_sites=cpg_sites,
            annotation_path=args.annotation_path,
            min_cpgs=checkpoint.get("gene_hub_min_cpgs", args.gene_hub_min_cpgs),
            group_names=group_names,
        )

    edge_index = test_ds.edge_index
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
        edge_attr=test_ds.edge_attr if conv_type == "pna" else None,
        positional_features=test_ds.positional_features,
        sequence_features=test_ds.sequence_features,
        pooling_mode=pooling_mode,
        group_ids=group_ids,
        group_names=group_names,
        group_head_dim=group_head_dim,
        group_combiner=group_combiner,
    )
    state_dict = {
        key: value
        for key, value in checkpoint["model_state_dict"].items()
        if not key.startswith("static_")
    }
    
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        if "size mismatch for chromosome_heads" in str(e) and pooling_mode == "chromosome":
            logger.info("Size mismatch detected with numerical sorting. Retrying with lexicographical chromosome sorting...")
            
            # Use lexicographical sorting
            annotations = load_annotations(artifacts_dir, cpg_sites=cpg_sites, annotation_path=args.annotation_path)
            chrom = annotations["chrom"].fillna("").astype(str)
            lex_chrom_names = sorted([name for name in chrom.unique() if name], key=lambda x: str(x))
            chrom_to_id = {name: idx for idx, name in enumerate(lex_chrom_names)}
            group_ids = torch.as_tensor([chrom_to_id.get(name, -1) for name in chrom], dtype=torch.long)
            
            # Recreate model with the lexicographical chromosome groupings
            model = SequenceGraphAgeModel(
                num_nodes=num_nodes,
                positional_dim=positional_dim,
                sequence_dim=sequence_dim,
                hidden_dim=hidden_dim,
                conv_type=conv_type,
                degree=degree,
                dropout=dropout,
                edge_index=edge_index,
                edge_attr=test_ds.edge_attr if conv_type == "pna" else None,
                positional_features=test_ds.positional_features,
                sequence_features=test_ds.sequence_features,
                pooling_mode=pooling_mode,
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
    pearson_corr, _ = pearsonr(y_true, y_pred)
    metrics = {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(pearson_corr),
        "num_test_samples": int(len(y_true)),
    }
    metrics_name = mode_filename("gnn_age.json", pooling_mode)
    predictions_name = mode_filename("gnn_age_predictions.npy", pooling_mode)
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
    parser.add_argument("--artifacts-dir", default="/workspace/epiwatch_code/artifacts/gnn/panel3833")
    parser.add_argument("--data-root", default="/workspace/data/computage_bench")
    parser.add_argument("--panel-path", default="/workspace/data/CpG_sites_names.tsv")
    parser.add_argument("--split-json", default="/workspace/data/computage_bench/balanced_train_test_split.json")
    parser.add_argument("--annotation-path", default="/workspace/data/humanmethylation450_15017482_v1-2.csv")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--pooling-mode", choices=["flat", "chromosome", "gene_hub"], default="flat")
    parser.add_argument("--group-head-dim", type=int, default=1)
    parser.add_argument("--group-combiner", choices=["none", "additive", "attention", "transformer"], default="none")
    parser.add_argument("--gene-hub-min-cpgs", type=int, default=2)
    parser.add_argument("--experiment-dir", default=None, help="Experiment directory containing models/ and metrics/.")
    parser.add_argument("--checkpoint-path", default=None, help="Explicit checkpoint path to evaluate.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)

    # Re-use the config loader from train.py logic if possible, or just implement here
    if config_args.config:
        with open(config_args.config) as f:
            config = json.load(f)
        # Filter config to only include keys that parser knows about
        valid_keys = {action.dest for action in parser._actions}
        config = {k: v for k, v in config.items() if k in valid_keys}
        parser.set_defaults(**config)
    
    parser.set_defaults(config=config_args.config)
    return parser.parse_args(remaining)


if __name__ == "__main__":
    evaluate(parse_args())

