"""Adaptive mixed-precision allocation, low-rank factorisation, and byte accounting."""
from .adaptive_quant import (
    allocate_adaptive_precision,
    low_rank_factorize_matrix,
    simulate_quantized_tensor,
)

__all__ = [
    "simulate_quantized_tensor",
    "low_rank_factorize_matrix",
    "allocate_adaptive_precision",
]
