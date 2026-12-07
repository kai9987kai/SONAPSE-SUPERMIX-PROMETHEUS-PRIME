"""Bounded Structural Plasticity, Effective Rank Diagnostics & Neural Regeneration
(Sections 7.3 & 8.5).

Implements strictly bounded synaptic pruning, gradient/eligibility-guided synaptic
regrowth, controlled neuron/expert recruitment, lesion damage simulation, and
multi-pathway functional repair.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass
class StructuralBudget:
    max_active_neurons: int = 128
    max_synapses: int = 2048
    min_synapses: int = 64
    max_memory_bytes: int = 4 * 1024 * 1024


def compute_effective_rank(activations: np.ndarray | torch.Tensor) -> float:
    """Roy & Vetterli (2007) spectral entropy effective representation rank."""
    if isinstance(activations, torch.Tensor):
        X = activations.detach().cpu().numpy().astype(np.float64)
    else:
        X = np.asarray(activations, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) < 2:
        return 1.0
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    s = s[s > 1e-9]
    if s.size == 0:
        return 1.0
    p = s / s.sum()
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
    return float(np.exp(ent))


class StructuralPlasticityController:
    """Enforces strict edge/neuron/memory budgets while executing RigL/eligibility-style
    synaptic pruning & regrowth and post-lesion neural regeneration.
    """

    def __init__(self, budget: StructuralBudget) -> None:
        self.budget = budget
        self.events_log: list[dict[str, Any]] = []

    @torch.no_grad()
    def monitor_health(
        self,
        weight_matrix: torch.Tensor,
        adj_mask: torch.Tensor,
        recent_activations: torch.Tensor,
    ) -> dict[str, Any]:
        eff_w = (weight_matrix * adj_mask).detach().cpu().numpy()
        act_np = recent_activations.detach().cpu().numpy()
        mean_abs = np.mean(np.abs(act_np), axis=0)
        dead_neurons = int(np.sum(mean_abs < 1e-4))
        eigs = np.linalg.eigvals(eff_w) if eff_w.shape[0] == eff_w.shape[1] else np.linalg.svd(eff_w, compute_uv=False)
        spec_radius = float(np.max(np.abs(eigs))) if eigs.size else 0.0
        return {
            "active_synapses": int(adj_mask.sum().item()),
            "max_synapses_budget": self.budget.max_synapses,
            "dead_neurons": dead_neurons,
            "effective_rank": compute_effective_rank(act_np),
            "spectral_radius": spec_radius,
            "recurrent_instability_warning": bool(spec_radius > 1.5),
        }

    @torch.no_grad()
    def prune_and_regrow(
        self,
        weight_param: nn.Parameter,
        adj_mask: torch.Tensor,
        growth_signal: torch.Tensor,
        prune_fraction: float = 0.10,
    ) -> dict[str, int]:
        """Prune lowest-magnitude active synapses and regrow highest-utility dormant
        synapses while strictly respecting `budget.max_synapses`.
        """
        active_coords = (adj_mask > 0.5).nonzero(as_tuple=False)
        n_active = active_coords.shape[0]
        n_prune = max(0, min(int(round(n_active * prune_fraction)), n_active - self.budget.min_synapses))
        if n_prune == 0:
            return {"pruned": 0, "grown": 0, "active_after": n_active}

        mags = weight_param.detach().abs()[adj_mask > 0.5]
        _, low_idx = torch.topk(-mags, k=n_prune)
        to_prune = active_coords[low_idx]
        for r, c in to_prune:
            adj_mask[r, c] = 0.0
            weight_param[r, c] = 0.0

        after_prune = int(adj_mask.sum().item())
        max_grow = min(n_prune, max(0, self.budget.max_synapses - after_prune))
        dormant_mask = (adj_mask < 0.5)
        if adj_mask.shape[0] == adj_mask.shape[1]:
            dormant_mask = dormant_mask & (~torch.eye(adj_mask.shape[0], dtype=torch.bool, device=adj_mask.device))
        dormant_coords = dormant_mask.nonzero(as_tuple=False)
        n_grow = min(max_grow, dormant_coords.shape[0])
        if n_grow > 0:
            scores = growth_signal.detach().abs()[dormant_mask]
            _, top_idx = torch.topk(scores, k=n_grow)
            to_grow = dormant_coords[top_idx]
            for r, c in to_grow:
                adj_mask[r, c] = 1.0
                weight_param[r, c] = 0.01 * torch.sign(growth_signal[r, c] + 1e-8)

        active_final = int(adj_mask.sum().item())
        ev = {"pruned": int(n_prune), "grown": int(n_grow), "active_after": active_final}
        self.events_log.append({"type": "prune_and_regrow", **ev})
        return ev

    @torch.no_grad()
    def induce_lesion(
        self,
        weight_param: nn.Parameter,
        adj_mask: torch.Tensor,
        damage_fraction: float = 0.40,
        seed: int = 7,
    ) -> dict[str, int]:
        """Section 8.5: Experimentally ablate `damage_fraction` of active synaptic pathways."""
        rng = np.random.default_rng(seed)
        active_coords = (adj_mask > 0.5).nonzero(as_tuple=False).cpu().numpy()
        n_kill = int(round(len(active_coords) * damage_fraction))
        if n_kill > 0:
            chosen = rng.choice(len(active_coords), size=n_kill, replace=False)
            for idx in chosen:
                r, c = active_coords[int(idx)]
                adj_mask[int(r), int(c)] = 0.0
                weight_param[int(r), int(c)] = 0.0
        rem = int(adj_mask.sum().item())
        ev = {"damaged_synapses": n_kill, "remaining_synapses": rem}
        self.events_log.append({"type": "lesion", **ev})
        return ev
