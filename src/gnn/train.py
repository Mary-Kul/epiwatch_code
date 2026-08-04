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

from src.data_loading import build_xy
from src.gnn.catalogs import load_expert_catalog
from src.gnn.checkpointing import (
    load_base_checkpoint_into_model,
    resolve_resume_checkpoint,
    save_checkpoint_v2,
)
from src.gnn.config import GraphConfig
from src.gnn.dataset import MethylationGraphDataset
from src.gnn.graph_building import build_comethylation_graph, save_graph_artifacts
from src.gnn.groups import load_annotations, load_chromosome_groups, load_gene_hub_groups
from src.gnn.model import SequenceGraphAgeModel, degree_histogram
from src.gnn.staging import (
    apply_training_stage,
    build_stage_optimizer,
    check_stage_early_stop,
    parse_training_stages,
)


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


def get_attention_scale(model):
    scale = getattr(model, "attention_scale", None)
    if scale is None:
        return None
    return float(scale.detach().cpu())


def run_epoch(model, loader, optimizer, device, writer=None, global_step=0, log_every_steps=100, args=None):
    torch, _ = require_torch()
    model.train()
    losses = []
    criterion = torch.nn.MSELoss()
    accumulation_steps = getattr(args, "grad_accumulation_steps", 1)
    optimizer.zero_grad()
    for batch_idx, batch in enumerate(loader, start=1):
        batch = batch.to(device)
        pred = model(batch)
        loss = criterion(pred, batch.y.view(-1))

        if getattr(args, "attention_variant", None) == "auxiliary" and hasattr(model, "aux_pred"):
            aux_loss = criterion(model.aux_pred, batch.y.view(-1))
            loss = loss + 0.5 * aux_loss

        (loss / accumulation_steps).backward()
        if batch_idx % accumulation_steps == 0 or batch_idx == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        loss_value = float(loss.detach().cpu())
        losses.append(loss_value)

        if batch_idx == 1 or batch_idx % log_every_steps == 0:
            logger.info(
                f"Step {global_step} | Pred: {pred.detach().cpu().numpy()} | True: {batch.y.view(-1).cpu().numpy()} | Loss: {loss_value:.4f}"
            )
        global_step += 1
        if writer is not None and (batch_idx == 1 or batch_idx % log_every_steps == 0):
            writer.add_scalar("loss/train_batch_mse", loss_value, global_step)
            writer.flush()
    return float(np.mean(losses)) if losses else np.nan, global_step


def prepare_flat_graph_artifacts(args, cpg_sites, sample_metadata, train_ids):
    """Builds and saves graph artifacts inside the experiment directory ONLY."""
    experiment_dir = (
        Path(args.experiment_dir)
        if args.experiment_dir
        else Path(args.artifacts_dir) / "experiments" / args.experiment_name
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)

    if (experiment_dir / "edge_index.pt").exists() and not getattr(args, "no_resume", False):
        logger.info("Found existing graph artifacts in %s, skipping build", experiment_dir)
        return experiment_dir

    logger.info("Building graph artifacts for mode '%s' in %s", args.edge_mode, experiment_dir)

    graph_train_ids = train_ids
    if getattr(args, "graph_max_train_samples", None):
        graph_train_ids = train_ids[: args.graph_max_train_samples]

    x_train, _, _, _ = build_xy(graph_train_ids, sample_metadata, cpg_sites, args.data_root)

    annotations = load_annotations(args.artifacts_dir, cpg_sites=cpg_sites, annotation_path=args.annotation_path)

    config = GraphConfig(
        corr_threshold=args.corr_threshold,
        same_chrom_corr_threshold=args.same_chrom_corr_threshold,
        local_corr_threshold=args.local_corr_threshold,
        local_distance_bp=args.local_distance_bp,
        edge_mode=args.edge_mode,
        same_gene_corr_threshold=args.same_gene_corr_threshold,
    )

    edge_index, edge_attr, impute_values, graph_metadata = build_comethylation_graph(
        x_train,
        annotations,
        config=config,
    )
    save_graph_artifacts(experiment_dir, edge_index, edge_attr, impute_values, graph_metadata)
    return experiment_dir


def train(args):
    torch, nn = require_torch()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    readout_mode = args.readout_mode or args.pooling_mode
    artifacts_dir = Path(args.artifacts_dir)
    experiment_name = args.experiment_name or f"gnn_age_{readout_mode}_{args.conv_type}"
    experiment_dir = (
        Path(args.experiment_dir) if args.experiment_dir else artifacts_dir / "experiments" / experiment_name
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)

    models_dir = experiment_dir / "models"
    models_dir.mkdir(exist_ok=True)
    checkpoint_path = models_dir / f"gnn_age_{readout_mode}.pt"
    last_checkpoint_path = models_dir / f"gnn_age_{readout_mode}.last.pt"

    tensorboard_dir = (
        Path(args.tensorboard_dir) if args.tensorboard_dir else artifacts_dir / "tensorboard" / experiment_name
    )
    writer = SummaryWriter(log_dir=str(tensorboard_dir))

    logger.info("Experiment artifacts will be written to %s", experiment_dir)
    logger.info("TensorBoard logs will be written to %s", tensorboard_dir)

    logger.info("Loading panel from %s", args.panel_path)
    import pandas as pd

    cpg_sites = pd.read_csv(args.panel_path, sep="\t")["CpG"].tolist()

    logger.info("Loading split info from %s", args.split_json)
    with open(args.split_json, "r") as f:
        splits = json.load(f)

    if "splits" in splits:
        sample_metadata = splits.get("sample_metadata", {})
        splits = splits["splits"]
    else:
        sample_metadata = {}

    if args.sanity_check:
        logger.info("Sanity check mode: using the same samples for training and validation")
        train_ids = splits["train"]
        val_ids = train_ids
    elif "val" in splits and splits["val"]:
        train_ids = splits["train"]
        val_ids = splits["val"]
        logger.info("Using explicit 'val' split from split JSON (%d samples)", len(val_ids))
    else:
        train_ids = splits["train"]
        val_ids = train_ids[: max(1, int(len(train_ids) * 0.1))]
        logger.info("Fallback: using first 10%% of train as val (%d samples)", len(val_ids))

    graph_artifacts_dir = prepare_flat_graph_artifacts(args, cpg_sites, sample_metadata, train_ids)

    train_ds = MethylationGraphDataset(
        train_ids,
        sample_metadata,
        cpg_sites,
        args.data_root,
        args.artifacts_dir,
        graph_artifacts_dir=graph_artifacts_dir,
        max_samples=args.max_train_samples,
    )
    val_ds = MethylationGraphDataset(
        val_ids,
        sample_metadata,
        cpg_sites,
        args.data_root,
        args.artifacts_dir,
        graph_artifacts_dir=graph_artifacts_dir,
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
    membership_matrix = None
    expert_catalog = None

    if readout_mode in {"go_linear_skip", "flat_plus_go_correction"}:
        catalog_dir = args.catalog_dir or (artifacts_dir / "catalogs" / "go" / "go_bp_panel3833_v1")
        expert_catalog = load_expert_catalog(catalog_dir, cpg_sites=cpg_sites)
        expert_catalog = expert_catalog.to(device)
        group_names = expert_catalog.expert_names
        logger.info("Using ExpertCatalog '%s' with %d experts", expert_catalog.catalog_version, expert_catalog.num_experts)
    elif readout_mode == "go_expert":
        from src.gnn.groups import load_go_expert_groups

        membership_matrix, group_names = load_go_expert_groups(args.artifacts_dir)
        membership_matrix = membership_matrix.to(device)
        logger.info("Using %d GO expert groups: %s", len(group_names), group_names)
    elif readout_mode == "chromosome":
        group_ids, group_names = load_chromosome_groups(
            args.artifacts_dir, len(cpg_sites), cpg_sites=cpg_sites, annotation_path=args.annotation_path
        )
        logger.info("Using %d chromosome groups: %s", len(group_names), group_names)
    elif readout_mode == "gene_hub":
        group_ids, group_names = load_gene_hub_groups(
            args.artifacts_dir,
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
        readout_mode=readout_mode,
        group_ids=group_ids,
        group_names=group_names,
        sanity_check=args.sanity_check,
        group_head_dim=args.group_head_dim,
        group_combiner=group_combiner,
        attention_variant=args.attention_variant,
        membership_matrix=membership_matrix,
        expert_catalog=expert_catalog,
    ).to(device)

    # Base checkpoint loading if requested
    if args.base_checkpoint:
        logger.info("Loading base checkpoint from %s with mode %s", args.base_checkpoint, args.base_load_mode)
        load_base_checkpoint_into_model(model, args.base_checkpoint, mode=args.base_load_mode, map_location=device)

    # Stages parsing
    stages_config = args.stages
    if stages_config:
        if isinstance(stages_config, str):
            stages_config = json.loads(stages_config)
        stages = parse_training_stages(stages_config)
        logger.info("Parsed %d training stages", len(stages))
    else:
        all_components = ["encoder"]
        if hasattr(model, "age_head"):
            all_components.append("flat_head")
        if hasattr(model, "go_readout"):
            all_components.append("go_readout")
        if hasattr(model, "alpha"):
            all_components.append("alpha")
        stages = parse_training_stages([{"name": "full", "epochs": args.epochs, "active_components": all_components}])

    start_epoch = 1
    best_val = float("inf")
    history = []
    global_step = 0
    patience_counter = 0
    saved_stage_index = None
    saved_optimizer_state_dict = None
    saved_scheduler_state_dict = None
    saved_stage_best_val = None
    saved_patience_counter = None

    resume_path = None
    checkpoint = None
    if not args.sanity_check and not args.no_resume:
        resume_path, checkpoint = resolve_resume_checkpoint(
            last_checkpoint_path, checkpoint_path, map_location=device
        )

    if resume_path is not None and checkpoint is not None:
        logger.info("Loading checkpoint from %s for resume", resume_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"] + 1
        if "best_val" in checkpoint:
            best_val = checkpoint["best_val"]
        if "history" in checkpoint:
            history = checkpoint["history"]
        if "global_step" in checkpoint:
            global_step = checkpoint["global_step"]
        if "stage_index" in checkpoint and checkpoint["stage_index"] is not None:
            saved_stage_index = checkpoint["stage_index"]
        saved_optimizer_state_dict = checkpoint.get("optimizer_state_dict")
        saved_scheduler_state_dict = checkpoint.get("scheduler_state_dict")
        saved_stage_best_val = checkpoint.get("stage_best_val")
        saved_patience_counter = checkpoint.get("patience_counter")
        logger.info(
            "Resuming from epoch %d with best_val %.4f (stage_index=%s, stage_best_val=%s, patience_counter=%s)",
            start_epoch,
            best_val,
            saved_stage_index,
            saved_stage_best_val,
            saved_patience_counter,
        )

    latest_val_loss = history[-1]["val_mse"] if history else float("inf")

    stage_ranges = []
    curr_epoch = 1
    for st in stages:
        st_start = curr_epoch
        st_end = curr_epoch + st.epochs - 1
        stage_ranges.append((st_start, st_end))
        curr_epoch = st_end + 1

    # Multi-stage training loop
    try:
        for stage_idx, stage in enumerate(stages):
            stage_start_epoch, stage_end_epoch = stage_ranges[stage_idx]

            if saved_stage_index is not None:
                if stage_idx < saved_stage_index:
                    logger.info("Skipping completed Stage %d/%d: %s", stage_idx + 1, len(stages), stage.name)
                    continue
                elif stage_idx == saved_stage_index:
                    first_epoch = start_epoch
                    if first_epoch > stage_end_epoch:
                        logger.info("Skipping completed Stage %d/%d: %s", stage_idx + 1, len(stages), stage.name)
                        continue
                else:
                    first_epoch = stage_start_epoch
            else:
                if stage_end_epoch < start_epoch:
                    logger.info("Skipping completed Stage %d/%d: %s", stage_idx + 1, len(stages), stage.name)
                    continue
                first_epoch = max(stage_start_epoch, start_epoch)

            if stage_idx > 0 and first_epoch == stage_start_epoch and latest_val_loss > best_val and checkpoint_path.exists():
                logger.info(
                    "Stage %d boundary rollback: latest val_mse (%.4f) > global best_val (%.4f). Reloading global best checkpoint weights.",
                    stage_idx + 1,
                    latest_val_loss,
                    best_val,
                )
                best_ckpt = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(best_ckpt["model_state_dict"])

            if first_epoch > stage_start_epoch:
                stage_best_val = saved_stage_best_val if saved_stage_best_val is not None else float("inf")
                patience_counter = saved_patience_counter if saved_patience_counter is not None else 0
            else:
                stage_best_val = float("inf")
                patience_counter = 0
            logger.info(
                "=== Starting Stage %d/%d: %s (epochs: %d-%d) ===",
                stage_idx + 1,
                len(stages),
                stage.name,
                first_epoch,
                stage_end_epoch,
            )

            optimizer = build_stage_optimizer(
                model, stage, base_lr=args.learning_rate, weight_decay=args.weight_decay if not args.sanity_check else 0.0
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=args.scheduler_patience, min_lr=1e-8, verbose=True
            )

            if saved_stage_index is not None and stage_idx == saved_stage_index:
                if saved_optimizer_state_dict is not None:
                    try:
                        optimizer.load_state_dict(saved_optimizer_state_dict)
                    except Exception as e:
                        logger.warning("Could not load optimizer state dict: %s", e)
                if saved_scheduler_state_dict is not None:
                    try:
                        scheduler.load_state_dict(saved_scheduler_state_dict)
                    except Exception as e:
                        logger.warning("Could not load scheduler state dict: %s", e)

            for epoch in range(first_epoch, stage_end_epoch + 1):
                model.current_epoch = epoch
                model.total_epochs = args.epochs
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
                latest_val_loss = val_loss
                attention_scale = get_attention_scale(model)
                old_lr = optimizer.param_groups[0]["lr"]
                if not args.sanity_check:
                    scheduler.step(val_loss)
                learning_rate = optimizer.param_groups[0]["lr"]
                lr_reduced = learning_rate < old_lr

                history.append(
                    {
                        "epoch": epoch,
                        "stage": stage.name,
                        "train_mse": train_loss,
                        "val_mse": val_loss,
                        "val_pearson": val_pearson,
                        "learning_rate": learning_rate,
                    }
                )
                writer.add_scalar("loss/train_mse", train_loss, epoch)
                writer.add_scalar("loss/val_mse", val_loss, epoch)
                writer.add_scalar("metrics/val_pearson", val_pearson, epoch)
                writer.add_scalar("optimizer/learning_rate", learning_rate, epoch)
                if attention_scale is not None:
                    writer.add_scalar("model/attention_scale", attention_scale, epoch)
                writer.flush()
                logger.info(
                    "epoch=%s stage=%s train_mse=%.4f val_mse=%.4f val_pearson=%.4f",
                    epoch,
                    stage.name,
                    train_loss,
                    val_loss,
                    val_pearson,
                )

                if val_loss < best_val:
                    best_val = val_loss
                    writer.add_scalar("loss/best_val_mse", best_val, epoch)

                    save_checkpoint_v2(
                        checkpoint_path=checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        best_val=best_val,
                        readout_mode=readout_mode,
                        catalog=expert_catalog,
                        base_checkpoint_path=args.base_checkpoint,
                        stages=stages_config,
                        stage_index=stage_idx,
                        stage_name=stage.name,
                        extra_metadata={
                            "stage_best_val": stage_best_val,
                            "patience_counter": patience_counter,
                            "global_step": global_step,
                            "history": history,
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
                    )

                stage_best_val, patience_counter, improved_stage, should_stop = check_stage_early_stop(
                    val_loss=val_loss,
                    stage_best_val=stage_best_val,
                    patience_counter=patience_counter,
                    patience_limit=args.early_stopping_patience,
                    lr_reduced=lr_reduced,
                )

                if improved_stage:
                    stage_checkpoint_path = models_dir / f"gnn_age_{readout_mode}.stage_{stage_idx}.pt"
                    save_checkpoint_v2(
                        checkpoint_path=stage_checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        best_val=best_val,
                        readout_mode=readout_mode,
                        catalog=expert_catalog,
                        base_checkpoint_path=args.base_checkpoint,
                        stages=stages_config,
                        stage_index=stage_idx,
                        stage_name=stage.name,
                        extra_metadata={
                            "stage_best_val": stage_best_val,
                            "patience_counter": patience_counter,
                            "global_step": global_step,
                            "history": history,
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
                    )

                save_checkpoint_v2(
                    checkpoint_path=last_checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_val=best_val,
                    readout_mode=readout_mode,
                    catalog=expert_catalog,
                    base_checkpoint_path=args.base_checkpoint,
                    stages=stages_config,
                    stage_index=stage_idx,
                    stage_name=stage.name,
                    extra_metadata={
                        "stage_best_val": stage_best_val,
                        "patience_counter": patience_counter,
                        "global_step": global_step,
                        "history": history,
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
                )

                if not args.sanity_check and should_stop:
                    logger.info(
                        "Early stopping triggered for Stage %d (%s) after %d epochs without stage improvement",
                        stage_idx + 1,
                        stage.name,
                        patience_counter,
                    )
                    break

            if not args.sanity_check:
                save_checkpoint_v2(
                    checkpoint_path=last_checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=stage_end_epoch,
                    best_val=best_val,
                    readout_mode=readout_mode,
                    catalog=expert_catalog,
                    base_checkpoint_path=args.base_checkpoint,
                    stages=stages_config,
                    stage_index=stage_idx + 1,
                    stage_name=stages[stage_idx + 1].name if stage_idx + 1 < len(stages) else stage.name,
                    extra_metadata={
                        "stage_best_val": float("inf"),
                        "patience_counter": 0,
                        "global_step": global_step,
                        "history": history,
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
                )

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
    parser.add_argument("--artifacts-dir", default="/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833")
    parser.add_argument("--data-root", default="/workspace/data/computage_bench")
    parser.add_argument("--panel-path", default="/workspace/data/CpG_sites_names.tsv")
    parser.add_argument("--split-json", default="/workspace/data/computage_bench/gnn_e1e4_train_val_test_split.json")
    parser.add_argument("--annotation-path", default="/workspace/data/humanmethylation450_15017482_v1-2.csv")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--conv-type", choices=["pna", "gcn"], default="pna")
    parser.add_argument("--pooling-mode", choices=["flat", "chromosome", "gene_hub", "go_expert"], default="flat")
    parser.add_argument(
        "--readout-mode",
        choices=["flat", "chromosome", "gene_hub", "go_expert", "go_linear_skip", "flat_plus_go_correction"],
        default=None,
    )
    parser.add_argument("--catalog-dir", default=None, help="Path to versioned ExpertCatalog directory.")
    parser.add_argument("--base-checkpoint", default=None, help="Path to base checkpoint for E2 or fine-tuning.")
    parser.add_argument("--base-load-mode", default="strict_backbone", help="strict_backbone or relaxed.")
    parser.add_argument("--stages", default=None, help="Training stages config (JSON list or string).")

    parser.add_argument("--group-head-dim", type=int, default=1)
    parser.add_argument(
        "--group-combiner",
        choices=["none", "additive", "attention", "transformer", "token_attention", "token_transformer"],
        default="none",
    )
    parser.add_argument(
        "--attention-variant",
        choices=["standard", "scheduled", "auxiliary", "path_dropout"],
        default="standard",
    )
    parser.add_argument("--gene-hub-min-cpgs", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--experiment-dir", default=None)
    parser.add_argument("--tensorboard-dir", default=None)
    parser.add_argument("--log-every-steps", type=int, default=10)
    parser.add_argument("--grad-accumulation-steps", type=int, default=1)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--scheduler-patience", type=int, default=5)

    parser.add_argument("--edge-mode", default="all")
    parser.add_argument("--corr-threshold", type=float, default=0.70)
    parser.add_argument("--same_chrom_corr_threshold", type=float, default=0.68)
    parser.add_argument("--local_corr_threshold", type=float, default=0.66)
    parser.add_argument("--same-gene-corr-threshold", type=float, default=0.66)
    parser.add_argument("--local_distance_bp", type=int, default=100000)
    parser.add_argument("--graph-max-train-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")

    if config_args.config:
        with open(config_args.config, "r") as f:
            config = json.load(f)
        parser.set_defaults(**config)

    return parser.parse_args(remaining)


if __name__ == "__main__":
    train(parse_args())
