import argparse
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader

from src.gnn.dataset import MethylationGraphDataset
from src.gnn.groups import load_chromosome_groups, load_gene_hub_groups
from src.gnn.model import SequenceGraphAgeModel, degree_histogram


def require_torch():
    return torch, torch.nn


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def load_train_config(config_path, valid_keys):
    if not config_path:
        return {}
    with open(config_path, "r") as f:
        config = json.load(f)
    return {k: v for k, v in config.items() if k in valid_keys}


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def split_train_val(sample_ids, val_fraction, seed):
    random.seed(seed)
    ids = list(sample_ids)
    random.shuffle(ids)
    val_size = int(len(ids) * val_fraction)
    return ids[val_size:], ids[:val_size]


def evaluate_metrics(model, loader, device):
    torch, _ = require_torch()
    model.eval()
    all_preds = []
    all_trues = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            all_preds.append(pred.cpu().numpy())
            all_trues.append(batch.y.view(-1).cpu().numpy())
    all_preds = np.concatenate(all_preds)
    all_trues = np.concatenate(all_trues)
    mse = np.mean((all_preds - all_trues) ** 2)
    pearson = np.corrcoef(all_preds, all_trues)[0, 1] if len(all_preds) > 1 else 0.0
    return {"mse": float(mse), "pearson": float(pearson)}


def evaluate_loss(model, loader, device):
    torch, _ = require_torch()
    model.eval()
    losses = []
    criterion = torch.nn.MSELoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            loss = criterion(pred, batch.y.view(-1))
            losses.append(float(loss.cpu()))
    return float(np.mean(losses)) if losses else np.nan


def run_epoch(model, loader, optimizer, device, writer=None, global_step=0, log_every_steps=100, args=None):
    torch, _ = require_torch()
    model.train()
    losses = []
    criterion = torch.nn.MSELoss()
    for batch_idx, batch in enumerate(loader, start=1):
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        loss = criterion(pred, batch.y.view(-1))
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        loss_value = float(loss.detach().cpu())
        losses.append(loss_value)
        
        if batch_idx == 1 or batch_idx % log_every_steps == 0:
            logger.info(f"Step {global_step} | Pred: {pred.detach().cpu().numpy()} | True: {batch.y.view(-1).cpu().numpy()} | Loss: {loss_value:.4f}")
        global_step += 1
        if writer is not None and (batch_idx == 1 or batch_idx % log_every_steps == 0):
            writer.add_scalar("loss/train_batch_mse", loss_value, global_step)
            writer.flush()
    return float(np.mean(losses)) if losses else np.nan, global_step


def train(args):
    torch, nn = require_torch()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    artifacts_dir = Path(args.artifacts_dir)
    experiment_name = args.experiment_name or f"gnn_age_{args.pooling_mode}_{args.conv_type}"
    experiment_dir = Path(args.experiment_dir) if args.experiment_dir else artifacts_dir / "experiments" / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    models_dir = experiment_dir / "models"
    models_dir.mkdir(exist_ok=True)
    checkpoint_path = models_dir / f"gnn_age_{args.pooling_mode}.pt"

    tensorboard_dir = Path(args.tensorboard_dir) if args.tensorboard_dir else artifacts_dir / "tensorboard" / experiment_name
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    
    logger.info("Experiment artifacts will be written to %s", experiment_dir)
    logger.info("TensorBoard logs will be written to %s", tensorboard_dir)

    logger.info("Loading panel from %s", args.panel_path)
    import pandas as pd
    cpg_sites = pd.read_csv(args.panel_path, sep="\t")["CpG"].tolist()

    logger.info("Loading split info from %s", args.split_json)
    with open(args.split_json, "r") as f:
        splits = json.load(f)
    
    # In some configs, splits is a dict with "train", "test" keys
    if "splits" in splits:
        sample_metadata = splits.get("sample_metadata", {})
        splits = splits["splits"]
    else:
        # Fallback to loading sample metadata from a separate file if needed
        sample_metadata = {} # This might need to be loaded from elsewhere

    if args.sanity_check:
        logger.info("Sanity check mode: using the same samples for training and validation")
        train_ids = splits["train"]
        val_ids = train_ids
    else:
        # For GNN we don't have a simple way to split yet, use the provided split
        train_ids = splits["train"]
        val_ids = splits.get("val", train_ids[:int(len(train_ids)*0.1)]) # Dummy split if val not present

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
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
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
            artifacts_dir, len(cpg_sites), cpg_sites=cpg_sites, annotation_path=args.annotation_path
        )
        logger.info("Using %d chromosome groups: %s", len(group_names), group_names)
    elif args.pooling_mode == "gene_hub":
        group_ids, group_names = load_gene_hub_groups(
            artifacts_dir,
            len(cpg_sites),
            cpg_sites=cpg_sites,
            annotation_path=args.annotation_path,
            min_cpgs=args.gene_hub_min_cpgs,
        )
        logger.info("Using %d gene-hub groups (min_cpgs=%d)", len(group_names), args.gene_hub_min_cpgs)

    group_combiner = args.group_combiner if args.group_combiner != "none" else None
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
        sanity_check=args.sanity_check,
        group_head_dim=args.group_head_dim,
        group_combiner=group_combiner,
    ).to(device)

    lr = args.learning_rate
    weight_decay = args.weight_decay
    if args.sanity_check:
        # No weight decay for sanity check to speed up overfitting
        weight_decay = 0.0
        logger.info("Sanity check mode: using weight_decay=%.4f", weight_decay)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=args.scheduler_patience,
        min_lr=1e-8,
        verbose=True,
    )

    start_epoch = 1
    best_val = float("inf")
    history = []
    global_step = 0
    patience_counter = 0

    if checkpoint_path.exists() and not args.sanity_check:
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
        for epoch in range(start_epoch, args.epochs + 1):
            train_loss, global_step = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                writer=writer,
                global_step=global_step,
                log_every_steps=args.log_every_steps,
                args=args,
            )
            val_metrics = evaluate_metrics(model, val_loader, device)
            val_loss = val_metrics["mse"]
            val_pearson = val_metrics["pearson"]
            old_lr = optimizer.param_groups[0]["lr"]
            if not args.sanity_check:
                scheduler.step(val_loss)
            learning_rate = optimizer.param_groups[0]["lr"]
            lr_reduced = learning_rate < old_lr

            history.append({
                "epoch": epoch, 
                "train_mse": train_loss, 
                "val_mse": val_loss, 
                "val_pearson": val_pearson,
                "learning_rate": learning_rate
            })
            writer.add_scalar("loss/train_mse", train_loss, epoch)
            writer.add_scalar("loss/val_mse", val_loss, epoch)
            writer.add_scalar("metrics/val_pearson", val_pearson, epoch)
            writer.add_scalar("optimizer/learning_rate", learning_rate, epoch)
            writer.flush()
            logger.info("epoch=%s train_mse=%.4f val_mse=%.4f val_pearson=%.4f", epoch, train_loss, val_loss, val_pearson)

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
                        "pooling_mode": args.pooling_mode,
                        "group_combiner": group_combiner,
                        "group_head_dim": args.group_head_dim,
                        "group_names": group_names,
                        "gene_hub_min_cpgs": args.gene_hub_min_cpgs,
                        "hidden_dim": args.hidden_dim,
                        "conv_type": args.conv_type,
                        "dropout": args.dropout,
                        "num_nodes": len(cpg_sites),
                        "positional_dim": train_ds.positional_features.shape[1],
                        "sequence_dim": train_ds.sequence_features.shape[1],
                    },
                    checkpoint_path,
                )
            else:
                patience_counter += 1
                if lr_reduced:
                    logger.info("Learning rate was reduced from %e to %e. Resetting early stopping patience counter to 0.", old_lr, learning_rate)
                    patience_counter = 0
                if not args.sanity_check and patience_counter >= args.early_stopping_patience:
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
    parser.add_argument("--artifacts-dir", default="/workspace/epiwatch_code/artifacts/gnn/panel3833")
    parser.add_argument("--data-root", default="/workspace/data/computage_bench")
    parser.add_argument("--panel-path", default="/workspace/data/CpG_sites_names.tsv")
    parser.add_argument("--split-json", default="/workspace/data/computage_bench/balanced_train_test_split.json")
    parser.add_argument("--annotation-path", default="/workspace/data/humanmethylation450_15017482_v1-2.csv")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--conv-type", choices=["pna", "gcn"], default="pna")
    parser.add_argument("--pooling-mode", choices=["flat", "chromosome", "gene_hub"], default="flat")
    parser.add_argument("--group-head-dim", type=int, default=1, help="Scalars emitted per group head (bottleneck width k).")
    parser.add_argument("--group-combiner", choices=["none", "additive", "attention", "transformer"], default="none", help="How per-group representations are combined into age.")
    parser.add_argument("--gene-hub-min-cpgs", type=int, default=2, help="Minimum CpGs per gene to form a gene-hub group.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--sanity-check", action="store_true", help="If true, use the same samples for training and validation.")
    parser.add_argument("--experiment-name", default=None, help="Name under artifacts-dir/experiments for this run.")
    parser.add_argument("--experiment-dir", default=None, help="Existing or explicit experiment directory to resume/write.")
    parser.add_argument("--tensorboard-dir", default=None, help="Directory for TensorBoard event logs.")
    parser.add_argument("--log-every-steps", type=int, default=10, help="Write batch training loss to TensorBoard every N steps.")
    parser.add_argument("--early-stopping-patience", type=int, default=15, help="Stop training after N epochs without validation improvement.")
    parser.add_argument("--scheduler-patience", type=int, default=5, help="Patience for ReduceLROnPlateau scheduler.")
    
    # Load from config if provided
    if config_args.config:
        with open(config_args.config, "r") as f:
            config = json.load(f)
        parser.set_defaults(**config)
        
    return parser.parse_args(remaining)


if __name__ == "__main__":
    train(parse_args())
