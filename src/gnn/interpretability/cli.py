import argparse
import logging
import sys
from pathlib import Path

from src.gnn.interpretability.config import InterpretabilityConfig
from src.gnn.interpretability.pipeline import (
    analyze_disease,
    analyze_hc_age,
    attribute_cohort,
    run_all,
    validate_setup,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        prog="python -m src.gnn.interpretability",
        description="EpiWatch GNN CpG Interpretability Suite (Exp11b)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--experiment-dir",
        default="/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/experiments/_frozen_current_best_exp11b",
        help="Path to frozen experiment directory",
    )
    parent.add_argument("--data-root", default="/workspace/data/computage_bench")
    parent.add_argument("--panel-path", default="/workspace/data/CpG_sites_names.tsv")
    parent.add_argument(
        "--split-json", default="/workspace/data/computage_bench/computage_train_stratified_split.json"
    )
    parent.add_argument(
        "--benchmark-split-json", default="/workspace/data/computage_bench/gnn_benchmark_split.json"
    )
    parent.add_argument("--output-dir", default=None, help="Output directory for interpretability artifacts")
    parent.add_argument("--n-steps", type=int, default=32, help="Number of path steps for IG")
    parent.add_argument(
        "--method", choices=["gauss-legendre", "riemann"], default="gauss-legendre"
    )
    parent.add_argument("--batch-size", type=int, default=16)
    parent.add_argument("--device", default="cuda")
    parent.add_argument("--max-samples", type=int, default=None)
    parent.add_argument("--force", action="store_true", help="Force recomputation")

    # Subcommand: validate
    subparsers.add_parser("validate", parents=[parent], help="Run 2-sample smoke validation check")

    # Subcommand: attribute
    attr_parser = subparsers.add_parser("attribute", parents=[parent], help="Compute IG attributions for a cohort")
    attr_parser.add_argument(
        "--cohort",
        default="hc-train",
        help="Target cohort name (e.g. hc-train, benchmark)",
    )

    # Subcommand: analyze-hc-age
    hc_parser = subparsers.add_parser("analyze-hc-age", parents=[parent], help="Analyze HC age CpG attributions")
    hc_parser.add_argument("--cohort", default="hc-train")

    # Subcommand: analyze-disease
    dis_parser = subparsers.add_parser("analyze-disease", parents=[parent], help="Analyze disease differential attributions")
    dis_parser.add_argument("--cohort", default="benchmark")

    # Subcommand: run-all
    subparsers.add_parser("run-all", parents=[parent], help="Run complete pipeline sequentially")

    return parser.parse_args(args)


def main():
    args = parse_args()
    config = InterpretabilityConfig.from_args(args)

    if args.command == "validate":
        validate_setup(config)
    elif args.command == "attribute":
        attribute_cohort(config, cohort_name=args.cohort, force=args.force)
    elif args.command == "analyze-hc-age":
        analyze_hc_age(config, cohort_name=args.cohort)
    elif args.command == "analyze-disease":
        analyze_disease(config, cohort_name=args.cohort)
    elif args.command == "run-all":
        run_all(config, force=args.force)


if __name__ == "__main__":
    main()
