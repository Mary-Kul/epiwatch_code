#!/usr/bin/env python3
"""Re-attribute stratified benchmark and regenerate disease volcanoes."""
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from src.gnn.interpretability.config import InterpretabilityConfig
from src.gnn.interpretability.pipeline import analyze_disease, attribute_cohort

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Target per Class (HC + disease classes). Small classes (PGS/RSD) use all available.
N_PER_CLASS = 128
N_CLASSES = 8  # CVD, HC, ISD, MBD, MSD, NDD, PGS, RSD
MAX_SAMPLES = N_PER_CLASS * N_CLASSES  # 1024; actual may be lower if a class is smaller


def rebuild_disease_grid(plots_dir: Path) -> Path:
    diseases = ["CVD", "ISD", "MBD", "MSD", "NDD", "PGS", "RSD"]
    paths = [plots_dir / f"benchmark_{d}_vs_hc_volcano.png" for d in diseases]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing per-disease plots: {missing}")

    fig, axes = plt.subplots(3, 3, figsize=(16, 14), dpi=140)
    axes = axes.ravel()
    for i, (d, p) in enumerate(zip(diseases, paths)):
        axes[i].imshow(mpimg.imread(p))
        axes[i].axis("off")
        axes[i].set_title(f"{d} vs HC", fontsize=12, pad=4)
    for j in range(len(diseases), len(axes)):
        axes[j].axis("off")
    fig.suptitle(
        f"Benchmark disease-vs-HC CpG attribution volcanoes (target n={N_PER_CLASS}/class)",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = plots_dir / "benchmark_all_diseases_volcano_grid.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved grid: %s", out)
    return out


def main() -> None:
    out_dir = Path(
        "/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/experiments/"
        "_frozen_current_best_exp11b/interpretability"
    )
    cfg = InterpretabilityConfig(
        output_dir=out_dir,
        device="cuda",
        batch_size=2,
        n_steps=32,
        max_samples=MAX_SAMPLES,
    )
    logger.info(
        "Re-attributing stratified benchmark (target %d/class, max_samples=%d)...",
        N_PER_CLASS,
        cfg.max_samples,
    )
    attribute_cohort(cfg, "benchmark", force=True)
    logger.info("Re-analyzing disease (+ per-class volcanoes)...")
    analyze_disease(cfg, "benchmark")
    rebuild_disease_grid(out_dir / "plots")
    logger.info("DONE")


if __name__ == "__main__":
    main()
