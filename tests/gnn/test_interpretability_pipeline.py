from pathlib import Path
import pytest

from src.gnn.interpretability.cli import parse_args
from src.gnn.interpretability.config import InterpretabilityConfig
from src.gnn.interpretability.pipeline import validate_setup


def test_cli_parse_args():
    args = parse_args(["validate", "--device", "cpu", "--n-steps", "10"])
    assert args.command == "validate"
    assert args.device == "cpu"
    assert args.n_steps == 10

    config = InterpretabilityConfig.from_args(args)
    assert config.device == "cpu"
    assert config.n_steps == 10


def test_pipeline_validate_smoke():
    exp_dir = Path("/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833/experiments/_frozen_current_best_exp11b")
    if not (exp_dir / "models" / "gnn_age_flat.pt").exists():
        pytest.skip("Frozen Exp11b checkpoint not found.")

    config = InterpretabilityConfig(
        experiment_dir=exp_dir,
        device="cpu",
        n_steps=10,
    )

    valid = validate_setup(config)
    assert valid is True
