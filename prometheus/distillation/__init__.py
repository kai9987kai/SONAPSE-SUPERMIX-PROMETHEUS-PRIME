"""Distillation, causal pruning, DAgger, and QAT routines."""
from .teachers import (
    CompactGRUPolicy,
    StraightThroughRowQuant,
    causal_prune_teacher_to_student,
    collect_teacher_trajectories,
    distillation_step_loss,
)

__all__ = [
    "StraightThroughRowQuant",
    "CompactGRUPolicy",
    "collect_teacher_trajectories",
    "causal_prune_teacher_to_student",
    "distillation_step_loss",
]
