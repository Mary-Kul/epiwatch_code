import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.gnn.interpretability.artifacts import (
    AGE_BIN_EDGES,
    assign_age_bin,
    load_attributions,
    plot_age_bin_top_cpg_grid,
    plot_age_bin_volcano_grid,
    plot_completeness,
    plot_full_skip_gcn_breakdown,
    plot_volcano,
    save_attributions,
    save_statistics,
    save_summary,
)
from src.gnn.interpretability.cohorts import CohortManager
from src.gnn.interpretability.config import InterpretabilityConfig
from src.gnn.interpretability.integrated_gradients import AttributionResult, IntegratedGradients
from src.gnn.interpretability.model_adapter import Exp11bModelAdapter
from src.gnn.interpretability.statistics import (
    analyze_age_bin_importance,
    analyze_disease_differential_cpgs,
    analyze_hc_age_cpgs,
)


logger = logging.getLogger(__name__)


def validate_setup(config: InterpretabilityConfig) -> bool:
    """
    Validation check on 2 samples to verify:
    1. Checkpoint immutability
    2. Identity: attr_full == attr_skip + attr_mediated (or attr_gcn)
    3. Completeness delta magnitude
    """
    logger.info("Running interpretability setup validation...")
    adapter = Exp11bModelAdapter(config)
    cohort_mgr = CohortManager(
        data_root=config.data_root,
        split_json=config.split_json,
        benchmark_split_json=config.benchmark_split_json,
        panel_path=config.panel_path,
        artifacts_dir=config.experiment_dir,
    )

    X, y_age, meta_df, sample_ids = cohort_mgr.load_cohort_data(
        "hc_train", adapter.cpg_sites, max_samples=2
    )

    ig = IntegratedGradients(adapter)
    res = ig.attribute(X, n_steps=config.n_steps, method=config.method, sample_ids=sample_ids)

    # 1. Verify identity: attr_full == attr_skip + attr_mediated
    decomp_diff = np.abs(res.attr_full - (res.attr_skip + res.attr_mediated))
    max_decomp_err = float(np.max(decomp_diff))
    logger.info("Decomposition identity max error: %.8e", max_decomp_err)
    if max_decomp_err > 1e-4:
        raise ValueError(f"Validation failed: Full/skip/mediated decomposition identity mismatch max error = {max_decomp_err}")

    # 2. Verify completeness delta magnitude
    max_delta = float(np.max(np.abs(res.delta)))
    mean_delta = float(np.mean(np.abs(res.delta)))
    logger.info("Validation completeness delta (Full): mean=%.6f, max=%.6f", mean_delta, max_delta)

    # 3. Verify checkpoint integrity
    if not adapter.verify_checkpoint_integrity():
        raise RuntimeError("Validation failed: Checkpoint hash changed during execution!")

    logger.info("Validation successful!")
    return True


def attribute_cohort(
    config: InterpretabilityConfig, cohort_name: str, force: bool = False
) -> AttributionResult:
    norm_cohort = cohort_name.replace("-", "_")
    attr_file = config.output_dir / "attributions" / f"attr_{norm_cohort}.npz"
    if attr_file.exists() and not force:
        logger.info("Attribution file %s exists. Loading saved result...", attr_file)
        return load_attributions(config.output_dir, norm_cohort)

    logger.info("Computing Integrated Gradients for cohort '%s'...", cohort_name)
    adapter = Exp11bModelAdapter(config)
    cohort_mgr = CohortManager(
        data_root=config.data_root,
        split_json=config.split_json,
        benchmark_split_json=config.benchmark_split_json,
        panel_path=config.panel_path,
        artifacts_dir=config.experiment_dir,
    )

    X, y_age, meta_df, sample_ids = cohort_mgr.load_cohort_data(
        cohort_name, adapter.cpg_sites, max_samples=config.max_samples
    )

    ig = IntegratedGradients(adapter)
    res = ig.attribute(
        X,
        n_steps=config.n_steps,
        method=config.method,
        sample_ids=sample_ids,
        chunk_size=config.batch_size,
    )

    save_attributions(config.output_dir, norm_cohort, res)
    plot_completeness(config.output_dir, res.delta, f"{norm_cohort}_completeness.png")
    plot_full_skip_gcn_breakdown(
        config.output_dir, res.attr_full, res.attr_skip, res.attr_mediated, f"{norm_cohort}_breakdown.png"
    )

    return res


def analyze_hc_age(config: InterpretabilityConfig, cohort_name: str = "hc_train") -> pd.DataFrame:
    norm_cohort = cohort_name.replace("-", "_")
    logger.info("Analyzing HC age CpG attributions for cohort '%s'...", cohort_name)
    adapter = Exp11bModelAdapter(config)
    res = load_attributions(config.output_dir, norm_cohort)

    cohort_mgr = CohortManager(
        data_root=config.data_root,
        split_json=config.split_json,
        benchmark_split_json=config.benchmark_split_json,
        panel_path=config.panel_path,
        artifacts_dir=config.experiment_dir,
    )
    sample_ids = res.sample_ids or cohort_mgr.get_cohort_sample_ids(norm_cohort, max_samples=res.attr_full.shape[0])
    meta_records = [cohort_mgr.all_sample_metadata.get(sid, {}) for sid in sample_ids]
    meta_df = pd.DataFrame(meta_records)

    ages = meta_df["Age"].values.astype(np.float64)
    dataset_ids = meta_df["DatasetID"].values if "DatasetID" in meta_df.columns else None

    df_stats = analyze_hc_age_cpgs(
        attributions=res.attr_full,
        ages=ages,
        dataset_ids=dataset_ids,
        cpg_names=adapter.cpg_sites,
        cov_type=config.cov_type,
        fdr_alpha=config.fdr_alpha,
    )

    save_statistics(config.output_dir, f"{norm_cohort}_hc_age_stats.csv", df_stats)
    plot_volcano(
        config.output_dir,
        df_stats,
        effect_col="beta_age",
        fdr_col="fdr_bh",
        title=f"HC Age CpG Attributions ({norm_cohort})",
        filename=f"{norm_cohort}_hc_age_volcano.png",
        fdr_alpha=config.fdr_alpha,
    )

    return df_stats


def _load_attr_and_ages(
    config: InterpretabilityConfig, cohort_name: str
) -> tuple[np.ndarray, np.ndarray, list]:
    norm = cohort_name.replace("-", "_")
    adapter = Exp11bModelAdapter(config)
    res = load_attributions(config.output_dir, norm)
    cohort_mgr = CohortManager(
        data_root=config.data_root,
        split_json=config.split_json,
        benchmark_split_json=config.benchmark_split_json,
        panel_path=config.panel_path,
        artifacts_dir=config.experiment_dir,
    )
    sample_ids = res.sample_ids or cohort_mgr.get_cohort_sample_ids(norm, max_samples=res.attr_full.shape[0])
    ages = np.array(
        [float(cohort_mgr.all_sample_metadata.get(sid, {}).get("Age", np.nan)) for sid in sample_ids],
        dtype=np.float64,
    )
    return res.attr_full, ages, adapter.cpg_sites


def analyze_age_bins(
    config: InterpretabilityConfig,
    scope: str = "train",
    top_n: int = 15,
    min_n: int = 12,
) -> Dict[str, Any]:
    """
    Per age-bin volcanoes: within-bin OLS attribution ~ age (same as HC age volcano).

    scope:
      - 'train': hc_train attributions only
      - 'all': hc_train + benchmark attributions concatenated
    """
    scope = scope.lower().replace("-", "_")
    logger.info("Analyzing age-bin volcanoes for scope='%s'...", scope)

    if scope == "train":
        attr, ages, cpg_names = _load_attr_and_ages(config, "hc_train")
        tag = "train"
    elif scope == "all":
        attr_tr, ages_tr, cpg_names = _load_attr_and_ages(config, "hc_train")
        attr_b, ages_b, _ = _load_attr_and_ages(config, "benchmark")
        attr = np.concatenate([attr_tr, attr_b], axis=0)
        ages = np.concatenate([ages_tr, ages_b], axis=0)
        tag = "all"
    else:
        raise ValueError("scope must be 'train' or 'all'")

    labels = assign_age_bin(ages)
    bin_counts: Dict[str, int] = {}
    volcano_paths: Dict[str, Path] = {}
    sig_counts: Dict[str, int] = {}

    for bin_name, _, _ in AGE_BIN_EDGES:
        mask = labels == bin_name
        n = int(mask.sum())
        bin_counts[bin_name] = n
        safe = bin_name.replace("<", "lt").replace("+", "plus").replace("-", "_")
        if n < min_n:
            logger.warning("Skipping age-bin volcano %s: n=%d < %d", bin_name, n, min_n)
            continue

        df_stats = analyze_hc_age_cpgs(
            attributions=attr[mask],
            ages=ages[mask],
            dataset_ids=None,
            cpg_names=cpg_names,
            cov_type=config.cov_type,
            fdr_alpha=config.fdr_alpha,
        )
        save_statistics(config.output_dir, f"{tag}_agebin_{safe}_age_volcano_stats.csv", df_stats)
        path = plot_volcano(
            config.output_dir,
            df_stats,
            effect_col="beta_age",
            fdr_col="fdr_bh",
            title=f"{bin_name}: attribution ~ age ({tag}; n={n})",
            filename=f"{tag}_agebin_{safe}_volcano.png",
            fdr_alpha=config.fdr_alpha,
            top_n=10,
        )
        volcano_paths[bin_name] = path
        sig_counts[bin_name] = int((df_stats["fdr_bh"] < config.fdr_alpha).sum())
        logger.info("%s volcano: n=%d, significant CpGs=%d", bin_name, n, sig_counts[bin_name])

    plot_age_bin_volcano_grid(
        config.output_dir,
        volcano_paths=volcano_paths,
        bin_counts=bin_counts,
        title=f"Age-bin CpG attribution volcanoes ({tag}; n={len(ages)})",
        filename=f"{tag}_agebin_volcano_grid.png",
    )

    # Keep the bar-grid as a secondary artifact (optional convenience).
    bin_tables, _ = analyze_age_bin_importance(attr, ages, cpg_names=cpg_names, min_n=min_n)
    plot_age_bin_top_cpg_grid(
        config.output_dir,
        bin_tables=bin_tables,
        bin_counts=bin_counts,
        title=f"Top CpGs by mean |IG| per age bin ({tag}; n={len(ages)})",
        filename=f"{tag}_agebin_top_cpg_grid.png",
        top_n=top_n,
    )

    summary = {
        "scope": tag,
        "n_samples": int(len(ages)),
        "bin_counts": bin_counts,
        "significant_cpgs_fdr05": sig_counts,
    }
    logger.info("Age-bin volcano analysis done: %s", summary)
    return summary


def analyze_disease(config: InterpretabilityConfig, cohort_name: str = "benchmark") -> pd.DataFrame:
    norm_cohort = cohort_name.replace("-", "_")
    logger.info("Analyzing disease differential attributions for cohort '%s'...", cohort_name)
    adapter = Exp11bModelAdapter(config)
    res = load_attributions(config.output_dir, norm_cohort)

    cohort_mgr = CohortManager(
        data_root=config.data_root,
        split_json=config.split_json,
        benchmark_split_json=config.benchmark_split_json,
        panel_path=config.panel_path,
        artifacts_dir=config.experiment_dir,
    )
    sample_ids = res.sample_ids or cohort_mgr.get_cohort_sample_ids(norm_cohort, max_samples=res.attr_full.shape[0])
    meta_records = [cohort_mgr.all_sample_metadata.get(sid, {}) for sid in sample_ids]
    meta_df = pd.DataFrame(meta_records)

    class_col = "Class" if "Class" in meta_df.columns else "Condition"
    classes = meta_df[class_col].astype(str).values
    diseases = (classes != "HC").astype(np.float64)
    ages = meta_df["Age"].values.astype(np.float64) if "Age" in meta_df.columns else None
    dataset_ids = meta_df["DatasetID"].values if "DatasetID" in meta_df.columns else None

    df_stats = analyze_disease_differential_cpgs(
        attributions=res.attr_full,
        diseases=diseases,
        ages=ages,
        dataset_ids=dataset_ids,
        cpg_names=adapter.cpg_sites,
        cov_type=config.cov_type,
        fdr_alpha=config.fdr_alpha,
    )

    save_statistics(config.output_dir, f"{norm_cohort}_disease_differential_stats.csv", df_stats)
    plot_volcano(
        config.output_dir,
        df_stats,
        effect_col="beta_disease",
        fdr_col="fdr_bh",
        title=f"Disease Differential CpG Attributions ({norm_cohort})",
        filename=f"{norm_cohort}_disease_volcano.png",
        fdr_alpha=config.fdr_alpha,
    )

    # Per-disease class vs HC volcanoes (model attribution differentials).
    analyze_disease_by_class(
        config,
        attributions=res.attr_full,
        meta_df=meta_df,
        cpg_names=adapter.cpg_sites,
        class_col=class_col,
        cohort_name=norm_cohort,
    )

    return df_stats


def analyze_disease_by_class(
    config: InterpretabilityConfig,
    attributions: np.ndarray,
    meta_df: pd.DataFrame,
    cpg_names: list,
    class_col: str = "Class",
    cohort_name: str = "benchmark",
    min_n_per_group: int = 8,
) -> Dict[str, pd.DataFrame]:
    """
    For each disease Class != HC, run disease-vs-HC differential attribution
    on the subset {disease, HC} and write a dedicated volcano + CSV.
    """
    classes = meta_df[class_col].astype(str).values
    ages = meta_df["Age"].values.astype(np.float64) if "Age" in meta_df.columns else None
    dataset_ids = meta_df["DatasetID"].values if "DatasetID" in meta_df.columns else None
    hc_mask = classes == "HC"
    n_hc = int(hc_mask.sum())

    results: Dict[str, pd.DataFrame] = {}
    disease_classes = sorted({c for c in classes if c != "HC" and c.lower() != "unknown"})
    logger.info(
        "Per-disease volcanoes for %s: HC n=%d, disease classes=%s",
        cohort_name,
        n_hc,
        disease_classes,
    )

    for disease in disease_classes:
        d_mask = classes == disease
        n_d = int(d_mask.sum())
        if n_d < min_n_per_group or n_hc < min_n_per_group:
            logger.warning(
                "Skipping %s vs HC: n_%s=%d, n_HC=%d (need >= %d each)",
                disease,
                disease,
                n_d,
                n_hc,
                min_n_per_group,
            )
            continue

        subset = d_mask | hc_mask
        disease_bin = (classes[subset] != "HC").astype(np.float64)
        ages_sub = ages[subset] if ages is not None else None
        ds_sub = dataset_ids[subset] if dataset_ids is not None else None

        df_stats = analyze_disease_differential_cpgs(
            attributions=attributions[subset],
            diseases=disease_bin,
            ages=ages_sub,
            dataset_ids=ds_sub,
            cpg_names=cpg_names,
            cov_type=config.cov_type,
            fdr_alpha=config.fdr_alpha,
        )
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in disease)
        save_statistics(
            config.output_dir,
            f"{cohort_name}_{safe}_vs_hc_disease_stats.csv",
            df_stats,
        )
        plot_volcano(
            config.output_dir,
            df_stats,
            effect_col="beta_disease",
            fdr_col="fdr_bh",
            title=f"{disease} vs HC CpG Attributions ({cohort_name}; n_{disease}={n_d}, n_HC={n_hc})",
            filename=f"{cohort_name}_{safe}_vs_hc_volcano.png",
            fdr_alpha=config.fdr_alpha,
        )
        results[disease] = df_stats
        logger.info(
            "%s vs HC: significant CpGs FDR<%.2f = %d",
            disease,
            config.fdr_alpha,
            int((df_stats["fdr_bh"] < config.fdr_alpha).sum()),
        )

    return results


def run_all(config: InterpretabilityConfig, force: bool = False) -> Dict[str, Any]:
    logger.info("Running full interpretability pipeline...")
    validate_setup(config)

    # Attribute first; analyze reads saved artifacts. Re-attribute missing cohorts
    # even when force=False so a partial previous run can resume cleanly.
    res_hc = attribute_cohort(config, "hc_train", force=force)
    if not (config.output_dir / "attributions" / "attr_hc_train.npz").exists():
        res_hc = attribute_cohort(config, "hc_train", force=True)

    res_bench = attribute_cohort(config, "benchmark", force=force)
    if not (config.output_dir / "attributions" / "attr_benchmark.npz").exists():
        res_bench = attribute_cohort(config, "benchmark", force=True)

    df_hc = analyze_hc_age(config, "hc_train")
    df_disease = analyze_disease(config, "benchmark")

    summary = {
        "experiment_dir": str(config.experiment_dir),
        "output_dir": str(config.output_dir),
        "n_steps": config.n_steps,
        "method": config.method,
        "max_samples": config.max_samples,
        "hc_train_samples": int(res_hc.attr_full.shape[0]),
        "benchmark_samples": int(res_bench.attr_full.shape[0]),
        "hc_completeness_mean_delta": float(np.mean(np.abs(res_hc.delta))),
        "benchmark_completeness_mean_delta": float(np.mean(np.abs(res_bench.delta))),
        "hc_age_significant_cpgs_fdr05": int((df_hc["fdr_bh"] < 0.05).sum()),
        "disease_significant_cpgs_fdr05": int((df_disease["fdr_bh"] < 0.05).sum()),
    }

    save_summary(config.output_dir, "summary.json", summary)
    logger.info("Pipeline completed successfully! Summary: %s", summary)
    return summary
