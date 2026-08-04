"""
Interpretability package for GNN CpG age prediction models.
"""

from src.gnn.interpretability.config import InterpretabilityConfig
from src.gnn.interpretability.model_adapter import Exp11bModelAdapter
from src.gnn.interpretability.integrated_gradients import IntegratedGradients, AttributionResult
from src.gnn.interpretability.cohorts import CohortManager

__all__ = [
    "InterpretabilityConfig",
    "Exp11bModelAdapter",
    "IntegratedGradients",
    "AttributionResult",
    "CohortManager",
]
