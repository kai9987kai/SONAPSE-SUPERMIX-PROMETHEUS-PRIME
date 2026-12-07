"""Bounded structural plasticity, effective rank monitoring, and lesion repair."""
from .structural import (
    StructuralBudget,
    StructuralPlasticityController,
    compute_effective_rank,
)

__all__ = [
    "StructuralBudget",
    "StructuralPlasticityController",
    "compute_effective_rank",
]
