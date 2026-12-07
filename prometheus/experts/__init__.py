"""Sparse specialist modules and Tether disagreement verification."""
from .sparse_moe import (
    SPECIALIST_NAMES,
    MultiTeacherDisagreementAggregator,
    SparseSpecialistMixture,
    SpecialistModule,
)

__all__ = [
    "SPECIALIST_NAMES",
    "SpecialistModule",
    "SparseSpecialistMixture",
    "MultiTeacherDisagreementAggregator",
]
