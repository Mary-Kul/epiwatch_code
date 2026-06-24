import argparse
import json
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data_loading import load_split_info
from src.feature_sets import get_panel_3833
from src.gnn.config import TrainConfig
from src.gnn.dataset import MethylationGraphDataset, require_torch
from src.gnn.groups import load_chromosome_groups, load_gene_hub_groups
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


def safe_experiment_name(name):
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name)


def resolve_experiment_dir(args):
    if args.experiment_dir:
        return Path(args.experiment_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = args.experiment_name or f"{timestamp}_{args.pooling_mode}_seed{args.seed}"
    return Path(args.artifacts_dir) / "experiments" / safe_experiment_name(name)


def resolve_tensorboard_dir(args, experiment_dir):
    if args.tensorboard_dir:
        return Path(args.tensorboard_dir) / experiment_dir.name
    return experiment_dir / "tensorboard"


def group_metadata(pooling_mode, group_ids, group_names):
    if group_ids is None or group_names is None:
        return {"pooling_mode": pooling_mode, "num_groups": None, "groups": []}

    counts = np.bincount(group_ids.cpu().numpy(), minlength=len(group_names)).tolist()
    groups = [
        {"id": idx, "name": name, "num_cpgs": int(counts[idx])}
        for idx, name in enumerate(group_names)
    ]
    return {"pooling_mode": pooling_mode, "num_groups": len(group_names), "groups": groups}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch, _ = require_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Ensure deterministic behavior for some operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set seed for python's built-in hash function
    import os
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id):
    torch, _ = require_torch()
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def split_train_val(sample_ids, val_fraction, seed):
    ids = list(sample_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    val_size = max(1, int(len(ids) * val_fraction))
    return ids[val_size:], ids[:val_size]


def run_epoch(model, loader, optimizer, device, writer=None, global_step=0, log_every_steps=100):
    torch, _ = require_torch()
    model.train()
    losses = []
    criterion = torch.nn.MSELoss()
    for batch_idx, batch in enumerate(loader, start=1):
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        loss = criterion(pred, batch.y.view(-1))
        
        # if batch_idx == 1 and global_step % 10 == 0:
        #     logger.info(f"Step {global_step} | Pred: {pred.detach().cpu().numpy()} | True: {batch.y.view(-1).cpu().numpy()} | Pred Var: {float(pred.var().cpu()) if len(pred) > 1 else 0}")
            
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().cpu())
        losses.append(loss_value)
        global_step += 1
        if writer is not None and (batch_idx == 1 or batch_idx % log_every_steps == 0):
            writer.add_scalar("loss/train_batch_mse", loss_value, global_step)
            writer.flush()
    return float(np.mean(losses)) if losses else np.nan, global_step


def evaluate_loss(model, loader, device):
    torch, _ = require_torch()
    model.eval()
    losses = []
    criterion = torch.nn.MSELoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            losses.append(float(criterion(pred, batch.y.view(-1)).cpu()))
    return float(np.mean(losses)) if losses else np.nan


def create_summary_writer(log_dir):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError("tensorboard is required for training logs. Install requirements.txt.") from exc
    return SummaryWriter(log_dir=str(log_dir))


def load_train_config(config_path, valid_keys):
    if config_path is None:
        return {}
    with open(config_path) as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Train config must be a JSON object: {config_path}")
    unknown_keys = sorted(set(config) - set(valid_keys))
    if unknown_keys:
        raise ValueError(f"Unknown train config keys in {config_path}: {unknown_keys}")
    return config


def train(args):
    torch, _ = require_torch()
    from torch_geometric.loader import DataLoader

    cfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        val_fraction=args.val_fraction,
    )
    set_seed(cfg.seed)

    artifacts_dir = Path(args.artifacts_dir)
    experiment_dir = resolve_experiment_dir(args)
    models_dir = experiment_dir / "models"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = resolve_tensorboard_dir(args, experiment_dir)
    effective_config = {
        **vars(args),
        "experiment_dir": str(experiment_dir),
        "tensorboard_dir_resolved": str(tensorboard_dir),
        "graph_artifacts_dir": str(artifacts_dir),
    }
    with open(experiment_dir / "effective_train_config.json", "w") as handle:
        json.dump(effective_config, handle, indent=2)
    writer = create_summary_writer(tensorboard_dir)
    logger.info("Experiment artifacts will be written to %s", experiment_dir)
    logger.info("TensorBoard logs will be written to %s", tensorboard_dir)

    cpg_sites = get_panel_3833(args.panel_path)
    splits, sample_metadata = load_split_info(args.split_json)
    
    if args.sanity_check:
        logger.info("Sanity check mode: using the same samples for training and validation")
        train_ids = splits["train"]
        val_ids = train_ids
    else:
        train_ids, val_ids = split_train_val(splits["train"], cfg.val_fraction, cfg.seed)

    train_ds = MethylationGraphDataset(
        train_ids,
        sample_metadata,
        cpg_sites,
        args.data_root,
        artifacts_dir,
        max_samples=args.max_train_samples,
    )
    val_ds = MethylationGraphDataset(
        val_ids,
        sample_metadata,
        cpg_sites,
        args.data_root,
        artifacts_dir,
        max_samples=args.max_val_samples,
    )

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    edge_index = train_ds.edge_index
    degree = degree_histogram(edge_index, len(cpg_sites)) if args.conv_type == "pna" else None
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    group_ids = None
    group_names = None
    if args.pooling_mode == "chromosome":
        group_ids, group_names = load_chromosome_groups(
            artifacts_dir,
            len(cpg_sites),
            cpg_sites=cpg_sites,
            annotation_path=args.annotation_path,
        )
        logger.info("Using chromosome pooling with %d groups: %s", len(group_names), group_names)
    elif args.pooling_mode == "gene_hub":
        group_ids, group_names = load_gene_hub_groups(
            artifacts_dir,
            len(cpg_sites),
            cpg_sites=cpg_sites,
            annotation_path=args.annotation_path,
            min_cpgs=args.gene_hub_min_cpgs,
        )
        logger.info(
            "Using gene hub pooling with %d groups at min_cpgs=%d",
            len(group_names),
            args.gene_hub_min_cpgs,
        )
    metadata = group_metadata(args.pooling_mode, group_ids, group_names)
    with open(experiment_dir / "group_metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)

    model = SequenceGraphAgeModel(
        num_nodes=len(cpg_sites),
        positional_dim=train_ds.positional_features.shape[1],
        sequence_dim=train_ds.sequence_features.shape[1],
        hidden_dim=args.hidden_dim,
        conv_type=args.conv_type,
        degree=degree,
        dropout=args.dropout,
        edge_index=edge_index,
        edge_attr=train_ds.edge_attr if args.conv_type == "pna" else None,
        positional_features=train_ds.positional_features,
        sequence_features=train_ds.sequence_features,
        pooling_mode=args.pooling_mode,
        group_ids=group_ids,
        group_names=group_names,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=4,
        factor=0.4,
        min_lr=1e-8,
    )

    best_val = float("inf")
    history = []
    global_step = 0
    start_epoch = 1
    patience_counter = 0

    checkpoint_path = models_dir / checkpoint_filename(args.pooling_mode)
    if checkpoint_path.exists():
        logger.info("Loading checkpoint from %s", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"] + 1
        if "best_val" in checkpoint:
            best_val = checkpoint["best_val"]
        if "history" in checkpoint:
            history = checkpoint["history"]
        if "global_step" in checkpoint:
            global_step = checkpoint["global_step"]
        if "patience_counter" in checkpoint:
            patience_counter = checkpoint["patience_counter"]
        logger.info("Resuming from epoch %d with best_val %.4f", start_epoch, best_val)

    try:
        for epoch in range(start_epoch, cfg.epochs + 1):
            train_loss, global_step = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                writer=writer,
                global_step=global_step,
                log_every_steps=args.log_every_steps,
            )
            val_loss = evaluate_loss(model, val_loader, device)
            scheduler.step(val_loss)
            learning_rate = optimizer.param_groups[0]["lr"]
            history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss, "learning_rate": learning_rate})
            writer.add_scalar("loss/train_mse", train_loss, epoch)
            writer.add_scalar("loss/val_mse", val_loss, epoch)
            writer.add_scalar("optimizer/learning_rate", learning_rate, epoch)
            writer.flush()
            logger.info("epoch=%s train_mse=%.4f val_mse=%.4f", epoch, train_loss, val_loss)

            if val_loss < best_val:
                best_val = val_loss
                patience_counter = 0
                writer.add_scalar("loss/best_val_mse", best_val, epoch)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "epoch": epoch,
                        "best_val": best_val,
                        "global_step": global_step,
                        "history": history,
                        "patience_counter": patience_counter,
                        "num_nodes": len(cpg_sites),
                        "positional_dim": train_ds.positional_features.shape[1],
                        "sequence_dim": train_ds.sequence_features.shape[1],
                        "hidden_dim": args.hidden_dim,
                        "conv_type": args.conv_type,
                        "dropout": args.dropout,
                        "pooling_mode": args.pooling_mode,
                        "group_names": group_names,
                        "group_metadata": metadata,
                        "gene_hub_min_cpgs": args.gene_hub_min_cpgs,
                    },
                    checkpoint_path,
                )
            else:
                patience_counter += 1
                if patience_counter >= args.early_stopping_patience:
                    logger.info("Early stopping triggered after %d epochs without improvement", patience_counter)
                    break
    finally:
        writer.close()

    with open(experiment_dir / "training_history.json", "w") as handle:
        json.dump(history, handle, indent=2)
    logger.info("Best validation MSE: %.4f", best_val)
    logger.info("Experiment complete: %s", experiment_dir)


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
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--conv-type", choices=["pna", "gcn"], default="pna")
    parser.add_argument("--pooling-mode", choices=["flat", "chromosome", "gene_hub"], default="flat")
    parser.add_argument("--gene-hub-min-cpgs", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--sanity-check", action="store_true", help="If true, use the same samples for training and validation.")
    parser.add_argument("--experiment-name", default=None, help="Name under artifacts-dir/experiments for this run.")
    parser.add_argument("--experiment-dir", default=None, help="Existing or explicit experiment directory to resume/write.")
    parser.add_argument("--tensorboard-dir", default=None, help="Directory for TensorBoard event logs.")
    parser.add_argument("--log-every-steps", type=int, default=10, help="Write batch training loss to TensorBoard every N steps.")
    parser.add_argument("--early-stopping-patience", type=int, default=15, help="Stop training after N epochs without validation improvement.")
    valid_keys = {action.dest for action in parser._actions}
    config = load_train_config(config_args.config, valid_keys)
    if config:
        parser.set_defaults(**config)
    parser.set_defaults(config=config_args.config)
    return parser.parse_args(remaining)


if __name__ == "__main__":
    train(parse_args())

