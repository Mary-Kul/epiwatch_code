import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.gnn.interpretability.integrated_gradients import AttributionResult

logger = logging.getLogger(__name__)


def get_subdirs(output_dir: Path) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    attr_dir = output_dir / "attributions"
    stats_dir = output_dir / "statistics"
    plots_dir = output_dir / "plots"

    attr_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    return {
        "root": output_dir,
        "attributions": attr_dir,
        "statistics": stats_dir,
        "plots": plots_dir,
    }


def save_attributions(output_dir: Path, cohort_name: str, result: AttributionResult) -> Path:
    subdirs = get_subdirs(output_dir)
    filepath = subdirs["attributions"] / f"attr_{cohort_name}.npz"
    tmp_path = subdirs["attributions"] / f".attr_{cohort_name}.{os.getpid()}.tmp.npz"

    kwargs = {
        "attributions": np.asarray(result.attributions, dtype=np.float32),
        "attr_full": np.asarray(result.attr_full, dtype=np.float32),
        "attr_skip": np.asarray(result.attr_skip, dtype=np.float32),
        "attr_mediated": np.asarray(result.attr_mediated, dtype=np.float32),
        "attr_gcn": np.asarray(result.attr_gcn, dtype=np.float32),
        "delta": np.asarray(result.delta, dtype=np.float32),
        "f_x": np.asarray(result.f_x, dtype=np.float32),
        "f_xbase": np.asarray(result.f_xbase, dtype=np.float32),
    }
    if result.sample_ids is not None:
        kwargs["sample_ids"] = np.array(result.sample_ids, dtype=object)

    np.savez_compressed(tmp_path, **kwargs)
    os.replace(tmp_path, filepath)
    logger.info("Saved attributions for '%s' to %s", cohort_name, filepath)
    return filepath


def load_attributions(output_dir: Path, cohort_name: str) -> AttributionResult:
    subdirs = get_subdirs(output_dir)
    filepath = subdirs["attributions"] / f"attr_{cohort_name}.npz"
    if not filepath.exists():
        raise FileNotFoundError(f"Attribution file not found: {filepath}")

    data = np.load(filepath, allow_pickle=True)
    sample_ids = data["sample_ids"].tolist() if "sample_ids" in data else None

    if "attributions" in data:
        attributions = data["attributions"]
    else:
        # Legacy fallback if saved as separate arrays
        attr_full = data["attr_full"]
        attr_skip = data["attr_skip"]
        attr_med = data.get("attr_mediated", data.get("attr_gcn"))
        attributions = np.stack([attr_full, attr_skip, attr_med], axis=-1)

    return AttributionResult(
        attributions=attributions,
        delta=data["delta"],
        f_x=data["f_x"],
        f_xbase=data["f_xbase"],
        sample_ids=sample_ids,
    )


def save_statistics(output_dir: Path, filename: str, df: pd.DataFrame) -> Path:
    subdirs = get_subdirs(output_dir)
    if not filename.endswith(".csv"):
        filename += ".csv"
    filepath = subdirs["statistics"] / filename
    df.to_csv(filepath, index=False)
    logger.info("Saved statistics table to %s", filepath)
    return filepath


def save_summary(output_dir: Path, filename: str, summary_dict: Dict[str, Any]) -> Path:
    subdirs = get_subdirs(output_dir)
    if not filename.endswith(".json"):
        filename += ".json"
    filepath = subdirs["root"] / filename
    with open(filepath, "w") as f:
        json.dump(summary_dict, f, indent=2)
    logger.info("Saved summary JSON to %s", filepath)
    return filepath


def plot_completeness(output_dir: Path, deltas: np.ndarray, filename: str = "completeness_distribution.png") -> Path:
    subdirs = get_subdirs(output_dir)
    filepath = subdirs["plots"] / filename

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    if deltas.ndim == 2:
        d_plot = deltas[:, 0]
    else:
        d_plot = deltas
    ax.hist(d_plot, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
    ax.set_title("Integrated Gradients Completeness Delta (Full)")
    ax.set_xlabel("Completeness Delta = [f(x) - f(x_base)] - sum(attributions)")
    ax.set_ylabel("Sample Count")
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(filepath)
    plt.close(fig)
    return filepath


def plot_volcano(
    output_dir: Path,
    df: pd.DataFrame,
    effect_col: str = "beta_age",
    fdr_col: str = "fdr_bh",
    title: str = "Volcano Plot",
    filename: str = "volcano_plot.png",
    label_col: str = "cpg_site",
    top_n: int = 10,
    fdr_alpha: float = 0.05,
) -> Path:
    subdirs = get_subdirs(output_dir)
    filepath = subdirs["plots"] / filename

    pvals = np.maximum(df[fdr_col].values, 1e-300)
    neg_log_p = -np.log10(pvals)
    effects = df[effect_col].values

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    sig_mask = df[fdr_col].values < fdr_alpha
    n_sig = int(sig_mask.sum())
    n_ns = int((~sig_mask).sum())

    ax.scatter(
        effects[~sig_mask],
        neg_log_p[~sig_mask],
        c="gray",
        alpha=0.5,
        s=15,
        label=f"FDR >= {fdr_alpha:g} (n={n_ns})",
        zorder=2,
    )
    ax.scatter(
        effects[sig_mask],
        neg_log_p[sig_mask],
        c="crimson",
        alpha=0.8,
        s=20,
        label=f"FDR < {fdr_alpha:g} (n={n_sig})",
        zorder=3,
    )

    ax.axhline(-np.log10(fdr_alpha), color="blue", linestyle="--", linewidth=1, label=f"FDR = {fdr_alpha:g}")
    ax.set_title(title)
    ax.set_xlabel(effect_col)
    ax.set_ylabel("-log10(FDR)")
    ax.grid(True, linestyle="--", alpha=0.5)

    ax.text(
        0.02,
        0.98,
        f"Significant: {n_sig}\nNot significant: {n_ns}\nTotal CpGs: {n_sig + n_ns}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.7", alpha=0.9),
        zorder=5,
    )

    if label_col in df.columns and top_n > 0 and len(df) > 0:
        top = df.nsmallest(min(top_n, len(df)), fdr_col)
        # Alternate label offsets to reduce overlap.
        offsets = [(6, 6), (6, -10), (-6, 6), (-6, -10), (10, 0), (-10, 0), (8, 12), (8, -14), (-8, 12), (-8, -14)]
        for i, (_, row) in enumerate(top.iterrows()):
            x = float(row[effect_col])
            y = float(-np.log10(max(float(row[fdr_col]), 1e-300)))
            dx, dy = offsets[i % len(offsets)]
            ax.annotate(
                str(row[label_col]),
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7,
                color="black",
                ha="left" if dx >= 0 else "right",
                va="bottom" if dy >= 0 else "top",
                arrowprops=dict(arrowstyle="-", color="0.45", lw=0.6),
                zorder=6,
            )

    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(filepath)
    plt.close(fig)
    return filepath


AGE_BIN_EDGES = [
    ("<18", -np.inf, 18.0),
    ("18-45", 18.0, 45.0),
    ("45-75", 45.0, 75.0),
    ("75+", 75.0, np.inf),  # covers 75–80 and 80+
]


def assign_age_bin(ages: np.ndarray) -> np.ndarray:
    ages = np.asarray(ages, dtype=np.float64)
    labels = np.array(["unbinned"] * len(ages), dtype=object)
    for name, lo, hi in AGE_BIN_EDGES:
        mask = (ages >= lo) & (ages < hi) if np.isfinite(hi) else (ages >= lo)
        labels[mask] = name
    return labels


def plot_age_bin_top_cpg_grid(
    output_dir: Path,
    bin_tables: Dict[str, pd.DataFrame],
    bin_counts: Dict[str, int],
    title: str,
    filename: str,
    top_n: int = 15,
    value_col: str = "mean_abs_attribution",
) -> Path:
    """
    2x2 grid: for each age bin, horizontal bars of top-N CpGs by mean |IG|.
    bin_tables values must contain columns: cpg_site, value_col.
    """
    subdirs = get_subdirs(output_dir)
    filepath = subdirs["plots"] / filename
    bin_order = [name for name, _, _ in AGE_BIN_EDGES]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=140)
    axes = axes.ravel()
    for ax, bin_name in zip(axes, bin_order):
        n = int(bin_counts.get(bin_name, 0))
        df = bin_tables.get(bin_name)
        ax.set_title(f"{bin_name}  (n={n})", fontsize=12)
        if df is None or df.empty or n == 0:
            ax.text(0.5, 0.5, "insufficient samples", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        top = df.nlargest(min(top_n, len(df)), value_col).iloc[::-1]
        ax.barh(top["cpg_site"], top[value_col], color="#2b5c8f", alpha=0.85, edgecolor="black", linewidth=0.4)
        ax.set_xlabel("Mean |IG attribution|")
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        ax.tick_params(axis="y", labelsize=8)

    fig.suptitle(title, fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved age-bin grid: %s", filepath)
    return filepath


def plot_age_bin_volcano_grid(
    output_dir: Path,
    volcano_paths: Dict[str, Path],
    bin_counts: Dict[str, int],
    title: str,
    filename: str,
) -> Path:
    """Compose a 2x2 grid from already-rendered per-bin volcano PNGs."""
    import matplotlib.image as mpimg

    subdirs = get_subdirs(output_dir)
    filepath = subdirs["plots"] / filename
    bin_order = [name for name, _, _ in AGE_BIN_EDGES]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=140)
    axes = axes.ravel()
    for ax, bin_name in zip(axes, bin_order):
        n = int(bin_counts.get(bin_name, 0))
        path = volcano_paths.get(bin_name)
        ax.set_title(f"{bin_name}  (n={n})", fontsize=12, pad=4)
        if path is None or not Path(path).exists() or n == 0:
            ax.text(0.5, 0.5, "insufficient samples", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue
        ax.imshow(mpimg.imread(path))
        ax.axis("off")

    fig.suptitle(title, fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved age-bin volcano grid: %s", filepath)
    return filepath


def plot_full_skip_gcn_breakdown(
    output_dir: Path,
    attr_full: np.ndarray,
    attr_skip: np.ndarray,
    attr_gcn: np.ndarray,
    filename: str = "decomposition_breakdown.png",
) -> Path:
    subdirs = get_subdirs(output_dir)
    filepath = subdirs["plots"] / filename

    mean_abs_full = float(np.mean(np.abs(attr_full)))
    mean_abs_skip = float(np.mean(np.abs(attr_skip)))
    mean_abs_gcn = float(np.mean(np.abs(attr_gcn)))

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    categories = ["Full IG", "Skip Path", "GCN-Mediated"]
    vals = [mean_abs_full, mean_abs_skip, mean_abs_gcn]
    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    bars = ax.bar(categories, vals, color=colors, alpha=0.85, edgecolor="black")
    ax.set_ylabel("Mean Absolute Attribution")
    ax.set_title("Attribution Decomposition Breakdown")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    for bar, val in zip(bars, vals):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + (max(vals) * 0.01 + 1e-6), f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(filepath)
    plt.close(fig)
    return filepath
