"""Multimodal encoders and Platonic alignment diagnostics."""
from .encoders import (
    SUPPORTED_MODALITIES,
    ModalityAdapter,
    MultimodalWorkspaceEncoder,
    apply_procrustes,
    cross_modal_retrieval_at_k,
    fit_orthogonal_procrustes,
    linear_cka,
    representational_similarity_rsa,
)

__all__ = [
    "SUPPORTED_MODALITIES",
    "ModalityAdapter",
    "MultimodalWorkspaceEncoder",
    "fit_orthogonal_procrustes",
    "apply_procrustes",
    "linear_cka",
    "representational_similarity_rsa",
    "cross_modal_retrieval_at_k",
]
