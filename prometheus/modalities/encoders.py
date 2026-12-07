"""Shared Multimodal Latent Workspace & Platonic Alignment (Section 5.1).

Maps 9 distinct input modalities into a common `d_latent` workspace and provides
contrastive/predictive/reconstruction objectives plus Orthogonal Procrustes,
Rank-k Subspace Procrustes, Linear CKA, RSA, and Cross-Modal Retrieval metrics.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

SUPPORTED_MODALITIES = (
    "text",
    "image_patch",
    "audio_speech",
    "temporal_sequence",
    "graph_mesh",
    "spatial_obs",
    "agent_state",
    "structured_numeric",
    "connectome_graph",
)


class ModalityAdapter(nn.Module):
    """Lightweight CPU-efficient modality encoder + reconstructor into shared latent space."""

    def __init__(self, in_dim: int, latent_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        mid = max(latent_dim, min(256, (in_dim + latent_dim) // 2))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, mid),
            nn.LayerNorm(mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Linear(latent_dim, in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def reconstruct(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class MultimodalWorkspaceEncoder(nn.Module):
    """Unified registry of modality-specific encoders mapping into `d_latent`."""

    def __init__(
        self,
        latent_dim: int = 64,
        modality_dims: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        default_dims = {
            "text": 128,
            "image_patch": 64,
            "audio_speech": 64,
            "temporal_sequence": 128,
            "graph_mesh": 128,
            "spatial_obs": 55,
            "agent_state": 32,
            "structured_numeric": 128,
            "connectome_graph": 64,
        }
        if modality_dims:
            default_dims.update(modality_dims)
        self.modality_dims = default_dims
        self.encoders = nn.ModuleDict({
            m: ModalityAdapter(d, latent_dim) for m, d in self.modality_dims.items()
        })
        self.modality_embeddings = nn.ParameterDict({
            m: nn.Parameter(torch.randn(1, latent_dim) * 0.02) for m in self.modality_dims
        })
        self.predictive_head = nn.Linear(latent_dim, latent_dim)

    def encode(self, x: torch.Tensor, modality: str = "structured_numeric") -> torch.Tensor:
        if modality not in self.encoders:
            raise KeyError(f"Unsupported modality {modality!r}; expected one of {list(self.encoders)}")
        expected = self.modality_dims[modality]
        if x.shape[-1] < expected:
            x = F.pad(x, (0, expected - x.shape[-1]))
        elif x.shape[-1] > expected:
            x = x[..., :expected]
        z = self.encoders[modality](x) + self.modality_embeddings[modality]
        return z

    def fuse(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Confidence-weighted mean pooling of any subset of simultaneously active modalities."""
        zs = [self.encode(t, m) for m, t in inputs.items()]
        if len(zs) == 1:
            return zs[0]
        stacked = torch.stack(zs, dim=0)
        return stacked.mean(dim=0)

    def reconstruction_loss(self, x: torch.Tensor, z: torch.Tensor, modality: str) -> torch.Tensor:
        expected = self.modality_dims[modality]
        if x.shape[-1] < expected:
            x_t = F.pad(x, (0, expected - x.shape[-1]))
        else:
            x_t = x[..., :expected]
        x_hat = self.encoders[modality].reconstruct(z)
        return F.mse_loss(x_hat, x_t)

    @staticmethod
    def contrastive_alignment_loss(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
        """Symmetric InfoNCE loss aligning paired cross-modal embeddings."""
        za = F.normalize(z_a, dim=-1)
        zb = F.normalize(z_b, dim=-1)
        logits = (za @ zb.t()) / temperature
        labels = torch.arange(za.shape[0], device=za.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def fit_orthogonal_procrustes(
    source_latents: np.ndarray,
    target_latents: np.ndarray,
    rank_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Orthogonal Procrustes (or Rank-k Truncated Subspace Procrustes)
    mapping mean-centred `source_latents` (N, D_s) -> `target_latents` (N, D_t).
    """
    A = np.asarray(source_latents, dtype=np.float64)
    B = np.asarray(target_latents, dtype=np.float64)
    mu_a = A.mean(axis=0, keepdims=True)
    mu_b = B.mean(axis=0, keepdims=True)
    Ac = A - mu_a
    Bc = B - mu_b
    # Pad narrower space if D_s != D_t
    d_max = max(Ac.shape[1], Bc.shape[1])
    if Ac.shape[1] < d_max:
        Ac = np.pad(Ac, ((0, 0), (0, d_max - Ac.shape[1])))
    if Bc.shape[1] < d_max:
        Bc = np.pad(Bc, ((0, 0), (0, d_max - Bc.shape[1])))
    M = Ac.T @ Bc
    U, _S, Vt = np.linalg.svd(M, full_matrices=False)
    if rank_k is not None and 0 < rank_k < U.shape[1]:
        R = U[:, :rank_k] @ Vt[:rank_k, :]
    else:
        R = U @ Vt
    R = R[: A.shape[1], : B.shape[1]]
    return R.astype(np.float32), mu_a.astype(np.float32), mu_b.astype(np.float32)


def apply_procrustes(x: np.ndarray, R: np.ndarray, mu_a: np.ndarray, mu_b: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float32) - mu_a) @ R + mu_b).astype(np.float32)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (Kornblith et al., 2019)."""
    Xc = np.asarray(X, dtype=np.float64) - np.mean(X, axis=0, keepdims=True)
    Yc = np.asarray(Y, dtype=np.float64) - np.mean(Y, axis=0, keepdims=True)
    hsic = float(np.linalg.norm(Yc.T @ Xc, ord="fro") ** 2)
    nx = float(np.linalg.norm(Xc.T @ Xc, ord="fro"))
    ny = float(np.linalg.norm(Yc.T @ Yc, ord="fro"))
    return hsic / max(nx * ny, 1e-12)


def representational_similarity_rsa(X: np.ndarray, Y: np.ndarray) -> float:
    """Spearman rank correlation between upper-triangular pairwise Euclidean RDMs."""
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    n = min(len(Xa), 256)
    Xa, Ya = Xa[:n], Ya[:n]
    dx = np.sqrt(np.maximum(0.0, ((Xa[:, None, :] - Xa[None, :, :]) ** 2).sum(axis=-1)))
    dy = np.sqrt(np.maximum(0.0, ((Ya[:, None, :] - Ya[None, :, :]) ** 2).sum(axis=-1)))
    iu = np.triu_indices(n, k=1)
    corr, _ = spearmanr(dx[iu], dy[iu])
    return float(corr) if np.isfinite(corr) else 0.0


def cross_modal_retrieval_at_k(Z_query: np.ndarray, Z_gallery: np.ndarray, ks: tuple[int, ...] = (1, 5)) -> dict[str, float]:
    q = np.asarray(Z_query, dtype=np.float32)
    g = np.asarray(Z_gallery, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
    sims = q @ g.T
    ranks = np.argsort(-sims, axis=1)
    gold = np.arange(len(q))[:, None]
    out: dict[str, float] = {}
    for k in ks:
        hit = np.any(ranks[:, :k] == gold, axis=1)
        out[f"recall_at_{k}"] = float(np.mean(hit))
    return out
